"""
Reads the SEPTA Summer 2026 Stop Summary (M1) CSV and, for each direction,
computes:
  K = number of stations passed by a rider who boards at the first station
  S = number of stops the train actually makes on that ride
in two ways:
  1. Baseline: deterministic load balance, alighting fractions h_i, the
     distribution of K, and E[S] from the request-stop probabilities
  2. Stochastic model: Monte Carlo over individual train runs with Poisson
     boardings and alightings
Every rider still onboard at the final station exits there.

Sample usage:
    python M1Model.py Summer_2026_Stop_Summary_M1.csv
    python M1Model.py data.csv --trains 63 --runs 40000
    python M1Model.py data.csv --direction Northbound --out results
    python M1Model.py data.csv --direction Southbound --save-plot fileName.png
"""

import argparse
import csv
import math
import random
import statistics
import sys


DIRECTIONS = ("Northbound", "Southbound")


# Load data
def loadStations(path, direction):
    """Return a list of dicts (name, on, off) ordered along the direction of
    travel. Stations are ordered by latitude: ascending for Northbound
    (69th St -> Norristown), descending for Southbound."""
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        needed = {"Direction", "Stop", "Lat", "Weekday_On", "Weekday_Of"}
        missing = needed - set(reader.fieldnames or [])
        if missing:
            sys.exit(f"CSV is missing expected columns: {sorted(missing)}")
        for r in reader:
            if r["Direction"].strip() != direction:
                continue
            name = r["Stop"].strip()
            if "employee" in name.lower():
                continue
            rows.append(
                {
                    "name": name,
                    "lat": float(r["Lat"]),
                    "on": float(r["Weekday_On"]),
                    "off": float(r["Weekday_Of"]),
                }
            )
    if len(rows) < 3:
        sys.exit(f"Found only {len(rows)} usable rows for {direction}.")
    rows.sort(key=lambda s: s["lat"], reverse=(direction == "Southbound"))
    return rows


"""Poisson sample. Large means are split into chunks of at most 30 and
summed, which is exact because sums of independent Poissons are Poisson
and it avoids underflow in exp(-lam)."""
def poisson(rng, lam):
    total = 0
    while lam > 0:
        chunk = min(lam, 30.0)
        lam -= chunk
        limit = math.exp(-chunk)
        k = 0
        p = 1.0
        while True:
            k += 1
            p *= rng.random()
            if p <= limit:
                break
        total += k - 1
    return total


def binomial(rng, n, p):
    """Binomial sample as a sum of Bernoulli trials."""
    if n <= 0 or p <= 0.0:
        return 0
    if p >= 1.0:
        return n
    rand = rng.random
    return sum(1 for _ in range(n) if rand() < p)


"""Deterministic recursion. Returns a dict of arrays/summary values.
Station index 0 is the first station (origin), N-1 is the terminal."""
def baseline(stations, trains):
    n = len(stations)
    on = [s["on"] for s in stations]
    off = [s["off"] for s in stations]
    lam_bi = [b / trains for b in on]
    lam_di = [a / trains for a in off]

    # Load balance: L_i = L_{i-1} + B_i - A_i
    load = []
    running = 0.0
    for i in range(n):
        running += on[i] - off[i]
        load.append(running)

    # Departing # fraction
    d = [0.0] * n
    warnings = []
    for i in range(1, n - 1):
        prev = load[i - 1]
        if prev <= 0:
            warnings.append(f"load is not positive arriving at {stations[i]['name']}")
            d[i] = 0.0
        else:
            d[i] = off[i] / prev
            if d[i] > 1.0:
                warnings.append(
                    f"alighting fraction above 1 at {stations[i]['name']}; capped at 1"
                )
                d[i] = 1.0
    d[n - 1] = 1.0

    # Distribution of K
    pk = [0.0] * n
    survive = 1.0
    for j in range(1, n):
        pk[j] = survive * d[j]
        survive *= 1.0 - d[j]

    # Request-stop probabilities at intermediate stations
    p_stop = [1.0] * n
    for i in range(1, n - 1):
        p_stop[i] = 1.0 - math.exp(-(lam_bi[i] + lam_di[i]))

    # E[S | K = j] = 1 + sum_{i=1}^{j-1} p_i
    es_given_k = [0.0] * n
    cum = 0.0
    for j in range(1, n):
        es_given_k[j] = 1.0 + cum
        if j < n - 1:
            cum += p_stop[j]

    ek = sum(j * pk[j] for j in range(n))
    sd_k = math.sqrt(sum(pk[j] * (j - ek) ** 2 for j in range(n)))
    es = sum(pk[j] * es_given_k[j] for j in range(n))

    arriving_terminal = load[n - 2]
    return {
        "lam_di": lam_di,
        "lam_bi": lam_bi,
        "load": load,
        "d": d,
        "pk": pk,
        "p_stop": p_stop,
        "ek": ek,
        "sd_k": sd_k,
        "es": es,
        "p_full": pk[n - 1],
        "arriving_terminal": arriving_terminal,
        "reported_terminal_offs": off[n - 1],
        "warnings": warnings,
    }


"""Monte Carlo over independent train runs.

Per run:
    * the group boarding at station 0 has size b_0 ~ Poisson(lambda_0)
    * at each later station: a_i = min(Poisson(lam_di), load) alight and
    b_i ~ Poisson(lambda_i) board (the terminal takes everyone)
    * each group member is among the alighting riders with probability
    a_i / load, so d_i ~ Binomial(group, a_i / load)
    * the train stops at station i if a_i + b_i >= 1
    * a group member exiting at station j has made S_j stops, counting
    every stopped-at station after the origin up to and including j
"""
def simulate(stations, trains, runs, seed):
    rng = random.Random(seed)
    n = len(stations)
    lam_bi = [s["on"] / trains for s in stations]
    lam_di = [s["off"] / trains for s in stations]

    exit_counts = [0] * n        # group members exiting at each station
    stop_counts = [0] * n        # runs in which the train stopped at each station
    runs_with_group = 0
    s_hist = {}                  # histogram of S over all group members
    k_sum = 0
    k_sq = 0
    s_sum = 0
    s_sq = 0
    total_riders = 0
    train_mean_s = []            # average S on each run
    train_mean_k = []            # average K on each run

    for _ in range(runs):
        ell = poisson(rng, lam_bi[0])   # load after the origin station
        group = ell
        if group == 0:
            continue
        runs_with_group += 1
        stops_so_far = 0
        run_s = 0
        run_k = 0
        run_n = group

        for j in range(1, n):
            if j == n - 1:
                alight = ell
                board = 0
            else:
                alight = min(poisson(rng, lam_di[j]), ell)
                board = poisson(rng, lam_bi[j])

            stopped = (alight + board) >= 1
            if stopped:
                stops_so_far += 1
                stop_counts[j] += 1

            if group > 0 and ell > 0:
                hazard = alight / ell
                d = binomial(rng, group, hazard)
                if d:
                    exit_counts[j] += d
                    total_riders += d
                    k_sum += d * j
                    k_sq += d * j * j
                    s_sum += d * stops_so_far
                    s_sq += d * stops_so_far * stops_so_far
                    s_hist[stops_so_far] = s_hist.get(stops_so_far, 0) + d
                    run_s += d * stops_so_far
                    run_k += d * j
                    group -= d

            ell = ell - alight + board

        train_mean_s.append(run_s / run_n)
        train_mean_k.append(run_k / run_n)

    if total_riders == 0:
        sys.exit("No group riders were simulated; check the inputs.")

    stop_counts[0] = runs_with_group  # the origin terminal is always served

    ek = k_sum / total_riders
    es = s_sum / total_riders
    var_k = max(k_sq / total_riders - ek * ek, 0.0)
    var_s = max(s_sq / total_riders - es * es, 0.0)

    # Quantiles of S from the histogram
    def quantile(q):
        target = q * total_riders
        running = 0
        for value in sorted(s_hist):
            running += s_hist[value]
            if running >= target:
                return value
        return max(s_hist)

    return {
        "runs": runs,
        "runs_with_group": runs_with_group,
        "pk": [c / total_riders for c in exit_counts],
        "s_pmf": {v: c / total_riders for v, c in sorted(s_hist.items())},
        "p_stop": [c / runs_with_group for c in stop_counts],
        "ek": ek,
        "sd_k": math.sqrt(var_k),
        "es": es,
        "sd_s": math.sqrt(var_s),
        "p_full": exit_counts[n - 1] / total_riders,
        "s_quantiles": {q: quantile(q) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "train_sd_s": statistics.pstdev(train_mean_s) if len(train_mean_s) > 1 else 0.0,
        "train_sd_k": statistics.pstdev(train_mean_k) if len(train_mean_k) > 1 else 0.0,
        "se_es": math.sqrt(var_s / total_riders) if total_riders else float("nan"),
    }


# Report
def report(direction, stations, trains, base, mc, out_prefix=None):
    n = len(stations)
    first = stations[0]["name"]
    last = stations[-1]["name"]
    print("=" * 78)
    print(f"{direction}: {first} -> {last}   ({n} stations, {trains} trains/weekday)")
    print("=" * 78)

    tot_on = sum(s["on"] for s in stations)
    tot_off = sum(s["off"] for s in stations)
    print(f"Reported weekday totals: {tot_on:,.0f} ons, {tot_off:,.0f} offs (not rescaled)")
    print(
        f"Riders arriving at the terminal (load balance): "
        f"{base['arriving_terminal']:,.0f} vs {base['reported_terminal_offs']:,.0f} reported offs"
    )
    for w in base["warnings"]:
        print(f"  warning: {w}")
    print()

    header = (
        f"{'Station':<26}{'ons':>7}{'offs':>7}{'lam/trn':>9}{'mu/trn':>8}"
        f"{'h_i':>7}{'P(K) base':>11}{'P(K) MC':>9}{'P(stop)':>9}{'P(stop) MC':>11}"
    )
    print(header)
    print("-" * len(header))
    for i, s in enumerate(stations):
        print(
            f"{s['name'][:25]:<26}{s['on']:>7.0f}{s['off']:>7.0f}"
            f"{base['lam_bi'][i]:>9.2f}{base['lam_di'][i]:>8.2f}"
            f"{base['d'][i]:>7.3f}{base['pk'][i]:>11.3f}{mc['pk'][i]:>9.3f}"
            f"{base['p_stop'][i]:>9.2f}{mc['p_stop'][i]:>11.2f}"
        )
    print()

    q = mc["s_quantiles"]
    print("Summary                                   Baseline    Monte Carlo")
    print(f"  Mean stations passed, E[K]              {base['ek']:>8.2f}    {mc['ek']:>8.2f}")
    print(f"  SD of K                                 {base['sd_k']:>8.2f}    {mc['sd_k']:>8.2f}")
    print(f"  Mean stops made, E[S]                   {base['es']:>8.2f}    {mc['es']:>8.2f}")
    print(f"  SD of S                                       n/a    {mc['sd_s']:>8.2f}")
    print(
        f"  P(rides the full line, K = {n - 1})"
        f"{'':<10}{base['p_full'] * 100:>7.1f}%   {mc['p_full'] * 100:>7.1f}%"
    )
    print(f"  Train-to-train SD of average S                n/a    {mc['train_sd_s']:>8.2f}")
    print(f"  Train-to-train SD of average K                n/a    {mc['train_sd_k']:>8.2f}")
    print(
        f"  S quantiles (5/25/50/75/95%)                  n/a    "
        f"{q[0.05]}/{q[0.25]}/{q[0.5]}/{q[0.75]}/{q[0.95]}"
    )
    print(f"  Monte Carlo standard error of E[S]            n/a    {mc['se_es']:>8.3f}")
    ratio = mc["es"] / mc["ek"] if mc["ek"] else float("nan")
    print(f"  Stops made per station passed (MC)            n/a    {ratio:>8.2f}")

    intermediate = range(1, n - 1)
    least = min(intermediate, key=lambda i: base["p_stop"][i])
    print(
        f"  Least-served intermediate station: {stations[least]['name']} "
        f"(P(stop) = {base['p_stop'][least]:.2f})"
    )
    print()

    if out_prefix:
        path = f"{out_prefix}_{direction.lower()}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                [
                    "station", "weekday_on", "weekday_off", "lambda_per_train",
                    "mu_per_train", "load_after", "h", "pK_baseline", "pK_mc",
                    "p_stop_baseline", "p_stop_mc",
                ]
            )
            for i, s in enumerate(stations):
                w.writerow(
                    [
                        s["name"], s["on"], s["off"], round(base["lam_bi"][i], 4),
                        round(base["lam_di"][i], 4), round(base["load"][i], 2),
                        round(base["d"][i], 4), round(base["pk"][i], 4),
                        round(mc["pk"][i], 4), round(base["p_stop"][i], 4),
                        round(mc["p_stop"][i], 4),
                    ]
                )
        print(f"Wrote station table to {path}\n")


"""Plot the distributions of K (stations passed) and S (stops made).

`results` is a list of (direction, stations, base, mc) tuples. One row of
plots is drawn per direction:
    left  - P(K = k): Monte Carlo bars with the baseline recursion overlaid
    right - P(S = s): Monte Carlo bars, with E[K] and E[S] marked so the
            gap caused by request stops is visible
"""
def plot_distributions(results, save_path=None, show=True):
    try:
        import matplotlib
        if not show:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping the plot "
              "(install it with: pip install matplotlib).")
        return

    rows = len(results)
    fig, axes = plt.subplots(rows, 2, figsize=(12, 4.2 * rows), squeeze=False)

    for r, (direction, stations, base, mc) in enumerate(results):
        n = len(stations)
        first, last = stations[0]["name"], stations[-1]["name"]
        ks = list(range(1, n))

        # --- K distribution -------------------------------------------------
        ax = axes[r][0]
        ax.bar(ks, [mc["pk"][k] for k in ks], color="#4C78A8", alpha=0.85,
               label="Monte Carlo")
        ax.plot(ks, [base["pk"][k] for k in ks], "o-", color="#E45756",
                markersize=4, linewidth=1.2, label="Baseline recursion")
        ax.axvline(mc["ek"], color="black", linestyle="--", linewidth=1,
                   label=f"E[K] = {mc['ek']:.1f}")
        ax.set_title(f"{direction}: stations passed (K)\n{first} to {last}")
        ax.set_xlabel("Stations passed before exiting, K")
        ax.set_ylabel("Probability")
        ax.set_xticks(ks[::2] if n > 12 else ks)
        ax.legend()

        # --- S distribution -------------------------------------------------
        ax = axes[r][1]
        svals = sorted(mc["s_pmf"])
        ax.bar(svals, [mc["s_pmf"][v] for v in svals], color="#59A14F",
               alpha=0.85, label="Monte Carlo")
        ax.axvline(mc["es"], color="black", linestyle="--", linewidth=1,
                   label=f"E[S] = {mc['es']:.1f}")
        ax.axvline(mc["ek"], color="#E45756", linestyle=":", linewidth=1.5,
                   label=f"E[K] = {mc['ek']:.1f}")
        ax.set_title(f"{direction}: stops made (S)\n"
                     f"SD of S = {mc['sd_s']:.1f}, "
                     f"train-to-train SD of mean = {mc['train_sd_s']:.1f}")
        ax.set_xlabel("Stops the train makes during the ride, S")
        ax.set_ylabel("Probability")
        ax.legend()

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200)
        print(f"Saved plot to {save_path}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="SEPTA M1 request-stop passenger-trip model (standard library only)."
    )
    parser.add_argument(
        "csv_path",
        nargs="?",
        default="Summer_2026_Stop_Summary_M1.csv",
        help="Path to the SEPTA Summer 2026 Stop Summary (M1) CSV",
    )
    parser.add_argument("--trains", type=int, default=63,
                        help="Weekday train trips per direction (default 63)")
    parser.add_argument("--runs", type=int, default=40000,
                        help="Monte Carlo train runs per direction (default 40000)")
    parser.add_argument("--direction", choices=("both",) + DIRECTIONS, default="both",
                        help="Direction to model (default: both)")
    parser.add_argument("--out", default=None,
                        help="Prefix for per-direction station-table CSV output")
    parser.add_argument("--plot", action="store_true",
                        help="Show distribution plots (requires matplotlib)")
    parser.add_argument("--save-plot", default=None, metavar="FILE.png",
                        help="Save the distribution plots to an image file "
                             "(requires matplotlib)")
    
    args = parser.parse_args()

    if args.trains < 1 or args.runs < 1:
        sys.exit("--trains and --runs must be positive integers.")

    directions = DIRECTIONS if args.direction == "both" else (args.direction,)
    results = []
    for k, direction in enumerate(directions):
        stations = loadStations(args.csv_path, direction)
        base = baseline(stations, args.trains)
        mc = simulate(stations, args.trains, args.runs, k + 2026)
        report(direction, stations, args.trains, base, mc, args.out)
        results.append((direction, stations, base, mc))

    if args.plot or args.save_plot:
        plot_distributions(results, save_path=args.save_plot, show=args.plot)


if __name__ == "__main__":
    main()

    