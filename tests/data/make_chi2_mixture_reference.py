"""Write chi2_mixture_reference.csv: exact P(sum_j lambda_j X_j > q), X_j ~ chi2(1), for the tests.

Run from the repository root with mpmath installed:

    python tests/data/make_chi2_mixture_reference.py

The exact values come from Ruben's (1962) series with beta = min(lambda) and
gamma_j = 1 - beta / lambda_j,

    P(Q <= q) = sum_k a_k P(chi2_{J+2k} <= q / beta),   a_0 = prod_j sqrt(beta / lambda_j),
    a_k = (1 / 2k) sum_{m=1..k} G_m a_{k-m},   G_m = sum_j gamma_j^m,

whose coefficients a_k are positive and sum to 1. For p <= 0.5 the upper-tail form
sum_k a_k P(chi2_{J+2k} > q / beta) is summed until the coefficient mass left, 1 - sum a_k,
which bounds the remaining terms, is below 1e-25 of the total. For p close to 1 the lower-tail
form is summed until P(chi2_{J+2k+2} <= q / beta), which bounds the remaining terms, is below
1e-25 of the total; p is 1 minus that sum. mpmath works with 100 digits, enough to resolve
1 - sum a_k below 1e-25 * 1e-50.

The statistics q were chosen to give p near 0.5, 0.05, 1e-3, 1e-6, 1e-10, 1e-20 and 1e-50 (or
q far below the mean); the reference p is exact at the stored q, whatever value it has.
"""

import csv
from pathlib import Path

import mpmath as mp
import numpy as np

mp.mp.dps = 100
TOL = mp.mpf("1e-25")
OUT = Path(__file__).with_name("chi2_mixture_reference.csv")


def _coefficients(lam):
    beta = min(lam)
    gam = [1 - beta / x for x in lam]
    a = [mp.sqrt(mp.fprod([beta / x for x in lam]))]
    G = []
    powers = list(gam)  # gamma_j^k, updated in place
    while True:
        yield beta, a[-1]
        k = len(a)
        G.append(mp.fsum(powers))
        powers = [p * g for p, g in zip(powers, gam, strict=True)]
        a.append(mp.fsum(G[k - 1 - r] * a[r] for r in range(k)) / (2 * k))


def upper_tail(q, lam):
    lam = [mp.mpf(x) for x in lam]
    q, J = mp.mpf(q), len(lam)
    total, mass = mp.mpf(0), mp.mpf(0)
    for k, (beta, ak) in enumerate(_coefficients(lam)):
        total += ak * mp.gammainc(mp.mpf(J + 2 * k) / 2, q / (2 * beta), mp.inf, regularized=True)
        mass += ak
        if 1 - mass < TOL * total:
            return total


def lower_tail(q, lam):
    lam = [mp.mpf(x) for x in lam]
    q, J = mp.mpf(q), len(lam)
    total = mp.mpf(0)
    for k, (beta, ak) in enumerate(_coefficients(lam)):
        total += ak * mp.gammainc(mp.mpf(J + 2 * k) / 2, 0, q / (2 * beta), regularized=True)
        if mp.gammainc(mp.mpf(J + 2 * k + 2) / 2, 0, q / (2 * beta), regularized=True) < TOL * total:
            return 1 - total


# The first 35 cases: weights and statistics as in the original file (unequal weights and two
# SKAT-like spectra from simulated rare-variant kernels).
ORIGINAL = {
    "unequal J=3, spread 2.8": (
        [0.6448377306547126, 0.5181578992010027, 0.2300093459043393],
        [
            1.050081100302537,
            3.7772502162254433,
            8.434673440323353,
            16.916624849929402,
            28.463271941956005,
            57.708545159109846,
            146.2050106904746,
        ],
    ),
    "unequal J=10, spread 3.9": (
        [
            0.9628271666106837,
            0.7771621191983361,
            0.7743905786978323,
            0.6487787857224196,
            0.5892291552281591,
            0.5571936034197089,
            0.5160338173520511,
            0.4825439619213127,
            0.2857780774415168,
            0.2466212169331929,
        ],
        [
            5.378237404072695,
            11.009029174911028,
            18.616822746868877,
            31.40979706471619,
            48.6222853050204,
            92.24191557568368,
            224.34495015089274,
        ],
    ),
    "unequal J=30, spread 6.5": (
        [
            0.9774412335514507,
            0.9417442765301514,
            0.9079544098783836,
            0.8554038431331654,
            0.8470643876449547,
            0.8072854582014939,
            0.7948996419816812,
            0.7804931780589308,
            0.7638400869207999,
            0.75092033130728,
            0.741783597169632,
            0.7303790716812977,
            0.7114250573137105,
            0.7090043792422567,
            0.7012651260178513,
            0.6855766698175415,
            0.6473884989072718,
            0.5506132154045567,
            0.5142869686536926,
            0.46810725845670015,
            0.4168881017291863,
            0.4036410395643443,
            0.403438627058811,
            0.39881263666061406,
            0.3915709891864727,
            0.3359081108834839,
            0.326112492868851,
            0.22722480647861915,
            0.1757941065131005,
            0.15126657098251073,
        ],
        [
            17.623469778763422,
            27.107174270463283,
            38.00329905269403,
            53.90114650825459,
            73.06970512497469,
            118.3738911721793,
            252.4519477172361,
        ],
    ),
    "SKAT rare J=10, spread 4.1": (
        [
            1.0,
            0.9239129376423103,
            0.8340926496957275,
            0.801842601368941,
            0.745526929794378,
            0.6773445352678858,
            0.6407901590449647,
            0.602334037420585,
            0.5574693832767075,
            0.2427671439662918,
        ],
        [
            6.5067823383358645,
            13.125208408851986,
            21.800095718931168,
            35.714245076651416,
            53.79034036000615,
            99.11115905954087,
            236.26461870553942,
        ],
    ),
    "SKAT rare J=50, spread 4.6": (
        [
            1.0,
            0.9769697748278257,
            0.9292260860536136,
            0.8957275011714166,
            0.8853719274109187,
            0.8695145364329042,
            0.8504670222890784,
            0.8306621317979987,
            0.8152194697972275,
            0.7994071002332193,
            0.7849344649360427,
            0.7784971167765296,
            0.7680523126943294,
            0.7545305718222234,
            0.7343114750944401,
            0.7220323797041817,
            0.6908529793990215,
            0.6815673241326471,
            0.6799854346451351,
            0.6636093302599123,
            0.6607805041425899,
            0.6558023724213333,
            0.6357757767505745,
            0.6185802338308078,
            0.6077705190206018,
            0.5920149511151699,
            0.5763553606900552,
            0.5742896475340783,
            0.5648073474713796,
            0.5468057529142455,
            0.5455418185061819,
            0.5175734958183162,
            0.5137378218944954,
            0.4969514252770893,
            0.47228095341250875,
            0.47062117358628114,
            0.4618530230570587,
            0.4440499365925597,
            0.43728151722174435,
            0.430048064648175,
            0.4172178907129855,
            0.4083431896563489,
            0.3936348672897933,
            0.3848586286727707,
            0.3689247413662088,
            0.35636782980459164,
            0.34802688042305246,
            0.3206426028456525,
            0.285279520473873,
            0.21564957025778844,
        ],
        [
            29.95478954781026,
            41.67929564561805,
            54.40173764665582,
            72.19204256845241,
            92.9601156652724,
            140.55460038714656,
            278.1362755396364,
        ],
    ),
}

TARGETS = [0.5, 0.05, 1e-3, 1e-6, 1e-10, 1e-20, 1e-50]


def _satterthwaite_q(target, lam):
    """A statistic with p near `target`: Q approximated by c * chi2(nu) with matching mean and variance."""
    from scipy import stats

    lam = np.asarray(lam)
    c, nu = (lam**2).sum() / lam.sum(), lam.sum() ** 2 / (lam**2).sum()
    return float(c * stats.chi2.isf(target, nu))


def cases():
    for family, (lam, qs) in ORIGINAL.items():
        for q in qs:
            yield family, lam, q, "upper"
    new = {
        "nearly equal J=4": [1.0, 1.0 - 1e-6, 1.0 - 2e-6, 1.0 - 3e-6],
        "J=200, spread 2": list(np.linspace(1.0, 0.5, 200)),
    }
    for family, lam in new.items():
        for target in TARGETS:
            yield family, lam, _satterthwaite_q(target, lam), "upper"
    near_one = {
        "small q, J=2": [1.0, 0.5],
        "small q, J=5, spread 100": [1.0, 0.3, 0.1, 0.05, 0.01],
        "small q, J=20, spread 1e3": list(np.geomspace(1.0, 1e-3, 20)),
        "small q, SKAT-like J=40": list(np.sort(np.random.default_rng(1).uniform(3.8, 38.0, 40))[::-1]),
    }
    for family, lam in near_one.items():
        for fraction in [1e-8, 1e-6, 1e-4, 1e-2]:
            yield family, lam, fraction * max(lam), "lower"


def main():
    with OUT.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["family", "q", "p_exact", "lambdas"])
        for family, lam, q, tail in cases():
            p = upper_tail(q, lam) if tail == "upper" else lower_tail(q, lam)
            writer.writerow([family, repr(float(q)), mp.nstr(p, 17), " ".join(repr(float(x)) for x in lam)])
            print(family, q, mp.nstr(p, 6), flush=True)


if __name__ == "__main__":
    main()
