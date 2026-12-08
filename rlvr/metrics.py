"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Yêu cầu 1 <= k <= n và 0 <= c <= n.")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b và families phải là dict.")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters phải là int dương (không nhận bool).")
    if not _is_int(seed):
        raise ValueError("seed phải là int (không nhận bool).")

    keys = set(a.keys())
    if not keys or keys != set(b.keys()) or keys != set(families.keys()):
        raise ValueError("Ba dict phải không rỗng và có cùng tập ID.")

    sorted_ids = sorted(keys, key=lambda item: item if isinstance(item, str) else "")
    by_family: dict[str, list[float]] = defaultdict(list)
    deltas_all: list[float] = []

    for task_id in sorted_ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Mỗi ID phải là chuỗi khác rỗng.")
        val_a = a[task_id]
        val_b = b[task_id]
        family = families[task_id]
        if not _is_finite_number(val_a) or not _is_finite_number(val_b):
            raise ValueError(f"Giá trị của a và b phải là số hữu hạn: {task_id}")
        if not _is_nonempty_str(family):
            raise ValueError(f"Tên họ phải là chuỗi khác rỗng: {task_id}")
        delta = float(val_a) - float(val_b)
        deltas_all.append(delta)
        by_family[family].append(delta)

    ordered_groups = [by_family[family] for family in sorted(by_family)]
    total_count = len(deltas_all)
    point_estimate = float(sum(deltas_all) / total_count)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for group in ordered_groups:
            m = len(group)
            for _ in range(m):
                acc += group[rng.randrange(m)]
        boot_means.append(acc / total_count)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return point_estimate, float(boot_means[lo_idx]), float(boot_means[hi_idx])


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list phải là dãy khác rỗng các int dương duy nhất.")
    if not all(_is_int(k) and k >= 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list phải chứa các int dương duy nhất.")
    if not isinstance(rows, list):
        raise ValueError("rows phải là list các dict.")
    if not rows:
        return {}

    by_ckpt_id: dict[tuple[str, str], dict] = {}
    ckpt_rows: dict[str, list[dict]] = defaultdict(list)
    ckpt_fam_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng trong rows phải là dict.")
        checkpoint = row.get("checkpoint")
        family = row.get("family")
        task_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (_is_nonempty_str(checkpoint) and _is_nonempty_str(family) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, id phải là str khác rỗng.")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx phải là int không âm.")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated phải là bool.")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct phải là int 0 hoặc 1.")
        if not _is_int(length) or length < 0:
            raise ValueError("length phải là int không âm.")

        key = (checkpoint, task_id)
        entry = by_ckpt_id.get(key)
        if entry is None:
            entry = {"family": family, "seen_idx": set(), "sampled": [], "greedy": []}
            by_ckpt_id[key] = entry
        elif entry["family"] != family:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) có nhiều hơn một họ.")

        if sample_idx in entry["seen_idx"]:
            raise ValueError(f"Trùng sample_idx={sample_idx} ở ({checkpoint}, {task_id}).")
        entry["seen_idx"].add(sample_idx)

        if greedy:
            entry["greedy"].append(row)
        else:
            entry["sampled"].append(row)

        ckpt_rows[checkpoint].append(row)
        ckpt_fam_rows[(checkpoint, family)].append(row)

    max_k = max(k_list)
    ckpt_pairs: dict[str, list[dict]] = defaultdict(list)
    ckpt_fam_pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)

    for (checkpoint, task_id), entry in sorted(by_ckpt_id.items()):
        n_sampled = len(entry["sampled"])
        if n_sampled < 1 or len(entry["greedy"]) != 1:
            raise ValueError(f"Cặp ({checkpoint}, {task_id}) phải có >= 1 mẫu thường và đúng 1 greedy.")
        if max_k > n_sampled:
            raise ValueError(f"k={max_k} vượt quá số mẫu thường ({n_sampled}) của ({checkpoint}, {task_id}).")
        ckpt_pairs[checkpoint].append(entry)
        ckpt_fam_pairs[(checkpoint, entry["family"])].append(entry)

    def aggregate(bucket_rows: list[dict], entries: list[dict]) -> dict:
        stats: dict[str, float] = {}
        num_pairs = len(entries)
        for k in k_list:
            stats[f"pass_at_{k}"] = float(
                sum(
                    pass_at_k(len(e["sampled"]), sum(r["correct"] for r in e["sampled"]), k)
                    for e in entries
                ) / num_pairs
            )
        stats["greedy_accuracy"] = float(sum(e["greedy"][0]["correct"] for e in entries) / num_pairs)
        num_rows = len(bucket_rows)
        stats["format_rate"] = float(sum(1 for r in bucket_rows if r["formatted"]) / num_rows)
        stats["truncation_rate"] = float(sum(1 for r in bucket_rows if r["truncated"]) / num_rows)
        stats["mean_length"] = float(sum(r["length"] for r in bucket_rows) / num_rows)
        return stats

    result: dict[str, dict] = {}
    for checkpoint in sorted(ckpt_rows):
        summary = aggregate(ckpt_rows[checkpoint], ckpt_pairs[checkpoint])
        families = sorted({entry["family"] for entry in ckpt_pairs[checkpoint]})
        summary["by_family"] = {
            family: aggregate(ckpt_fam_rows[(checkpoint, family)], ckpt_fam_pairs[(checkpoint, family)])
            for family in families
        }
        result[checkpoint] = summary
    return result
