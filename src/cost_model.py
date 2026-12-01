"""Cost-effectiveness proxy for edge, cloud and cascade deployment.

Prices (third-party trackers of AWS us-east-1 on-demand, retrieved 2026-10-12;
see paper for URLs): g6e.xlarge (1x L40S) $1.861/h, 1-yr savings plan $1.407/h,
3-yr $0.965/h, spot ~$0.87/h; g4dn.xlarge (1x T4) $0.526/h. Measured throughput
on our L40S is used; no T4 throughput is extrapolated.
"""

import pandas as pd

from common import RESULTS

L40S_PRICE = {"spot": 0.87, "3yr_savings": 0.965, "1yr_savings": 1.407, "on_demand": 1.861, "on_demand_mumbai": 2.235}
BASE_PRICE = L40S_PRICE["on_demand"]
KWH_PRICE = {"low": 0.08, "base": 0.15, "high": 0.30}
EDGE_DEVICE_USD, EDGE_LIFE_YEARS = 300.0, 3.0     # dedicated mid-range smartphone (0 if clinician's own phone)
UTILIZATION = {"low": 0.10, "base": 0.50, "high": 0.90}
VOLUMES = [100, 1_000, 10_000]                      # images per day
WORK_DAYS = 250


def per_1000(eff, price=BASE_PRICE, util=UTILIZATION["base"], kwh=KWH_PRICE["base"]):
    """Cloud $ per 1000 images: instance time at given utilisation of measured throughput + GPU energy."""
    compute = price / 3600 / (eff.gpu_img_per_s_bs64 * util) * 1000
    energy = eff.gpu_J_per_img * 1000 / 3.6e6 * kwh
    return compute + energy


def dedicated_annual(volume, price=BASE_PRICE):
    """Always-on single instance (real-time service) vs. images served per year."""
    return price * 24 * 365, volume * WORK_DAYS


def main():
    eff = pd.read_csv(RESULTS / "efficiency.csv").set_index("model")
    rows = []
    for m, e in eff.iterrows():
        rows.append({"model": m, "label": e.label, "usd_per_1000_marginal": per_1000(e),
                     "usd_per_1000_spot": per_1000(e, L40S_PRICE["spot"]),
                     "usd_per_1000_low_util": per_1000(e, util=UTILIZATION["low"]),
                     "gpu_J_per_img": e.gpu_J_per_img,
                     "capacity_img_per_day_one_gpu": e.gpu_img_per_s_bs64 * 3600 * 24})
    per_model = pd.DataFrame(rows)
    per_model.to_csv(RESULTS / "cost_per_model.csv", index=False)

    ops = pd.read_csv(RESULTS / "cascade_operating_points.csv")
    ops = ops[(ops.status == "ok") & (ops.set == "ham_test")]
    scen = []
    for _, op in ops.iterrows():
        cloud = eff.loc[op.cloud]
        c1000 = per_1000(cloud)
        edge_dev = EDGE_DEVICE_USD / EDGE_LIFE_YEARS
        for vol in VOLUMES:
            n = vol * WORK_DAYS
            inst_year, _ = dedicated_annual(vol)
            scen.append({
                "edge": op.edge, "cloud": op.cloud, "unc": op.unc, "safety": op.safety, "referral": op.referral,
                "volume_per_day": vol,
                "cloud_only_marginal_usd_yr": c1000 * n / 1000,
                "cascade_marginal_usd_yr": c1000 * n * op.referral / 1000,
                "edge_device_usd_yr": edge_dev,
                "cloud_only_dedicated_usd_yr": inst_year,
                "cloud_only_dedicated_usd_per_1000": inst_year / n * 1000,
            })
    pd.DataFrame(scen).to_csv(RESULTS / "cost_scenarios.csv", index=False)

    # One-way sensitivity of cascade-vs-cloud saving (marginal pricing) for the primary operating point.
    if len(ops):
        op = ops.sort_values("referral").iloc[0]
        cloud = eff.loc[op.cloud]
        base = dict(price=BASE_PRICE, util=UTILIZATION["base"], kwh=KWH_PRICE["base"], referral=op.referral, volume=1000)

        def saving(price, util, kwh, referral, volume):
            n = volume * WORK_DAYS
            return per_1000(cloud, price, util, kwh) * n / 1000 * (1 - referral) - EDGE_DEVICE_USD / EDGE_LIFE_YEARS

        ranges = {"price": (L40S_PRICE["spot"], L40S_PRICE["on_demand_mumbai"]), "util": (UTILIZATION["low"], UTILIZATION["high"]),
                  "kwh": (KWH_PRICE["low"], KWH_PRICE["high"]), "referral": (max(0.0, op.referral - 0.1), min(1.0, op.referral + 0.1)),
                  "volume": (100, 10_000)}
        tor = []
        for k, (lo, hi) in ranges.items():
            tor.append({"parameter": k, "low_value": lo, "high_value": hi,
                        "saving_low": saving(**(base | {k: lo})), "saving_high": saving(**(base | {k: hi})),
                        "saving_base": saving(**base)})
        pd.DataFrame(tor).to_csv(RESULTS / "cost_tornado.csv", index=False)
    print(per_model.to_string(float_format="%.4f"))


if __name__ == "__main__":
    main()
