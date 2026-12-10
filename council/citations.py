"""Vetted citation registry for the pm-maker model council.

Every ``academic_basis`` entry in a council review must cite one of the keys
below (the JSON schema enumerates them), so a reviewer cannot invent a source.

Provenance: each DOI was resolved against the Crossref REST API on 2026-12-10
and its title, venue, volume, issue and pages were checked. Items without a DOI
(working papers, one journal without Crossref registration) carry a URL or
venue string instead, and ``peer_reviewed`` is False for anything that has not
appeared in a refereed journal. Years follow the print issue (Crossref
sometimes reports the earlier online-first year).
"""

from __future__ import annotations

from dataclasses import dataclass

FAMILIES: dict[str, str] = {
    "INV": "Inventory risk & flow toxicity (Glosten-Milgrom / Avellaneda-Stoikov)",
    "QUE": "Queue-priority realism (Cont-Stoikov / Moallemi-Yuan)",
    "OVF": "Backtest-overfitting controls (Bailey-Lopez de Prado)",
    "PMK": "Prediction-market microstructure (Wolfers-Zitzewitz)",
    "CLU": "Multi-way clustered inference & bootstrap (Cameron-Gelbach-Miller)",
}


@dataclass(frozen=True)
class Citation:
    key: str
    authors: str
    year: int
    title: str
    venue: str
    locator: str  # volume(issue), pages -- or report number for working papers
    doi: str | None
    url: str | None
    peer_reviewed: bool
    families: tuple[str, ...]
    use: str  # what the council relies on this source for

    def reference(self) -> str:
        """One-line APA-style reference."""
        where = f"{self.venue}, {self.locator}" if self.locator else self.venue
        link = f" https://doi.org/{self.doi}" if self.doi else (f" {self.url}" if self.url else "")
        flag = "" if self.peer_reviewed else " [not peer-reviewed]"
        return f"{self.authors} ({self.year}). {self.title}. {where}.{link}{flag}"


def _c(key, authors, year, title, venue, locator, doi, families, use, *, url=None, peer_reviewed=True):
    return Citation(key, authors, year, title, venue, locator, doi, url, peer_reviewed, tuple(families), use)


_ENTRIES: tuple[Citation, ...] = (
    # ---------------------------------------------------------------- INV
    _c("glosten_milgrom_1985", "Glosten, L. R., & Milgrom, P. R.", 1985,
       "Bid, ask and transaction prices in a specialist market with heterogeneously informed traders",
       "Journal of Financial Economics", "14(1), 71-100", "10.1016/0304-405X(85)90044-3", ["INV", "QUE"],
       "The spread compensates liquidity providers for trading against better-informed flow; a fill is itself news."),
    _c("kyle_1985", "Kyle, A. S.", 1985, "Continuous auctions and insider trading",
       "Econometrica", "53(6), 1315-1335", "10.2307/1913210", ["INV"],
       "Price impact of informed order flow; informed traders hide in noise flow."),
    _c("ho_stoll_1981", "Ho, T., & Stoll, H. R.", 1981,
       "Optimal dealer pricing under transactions and return uncertainty",
       "Journal of Financial Economics", "9(1), 47-73", "10.1016/0304-405X(81)90020-9", ["INV"],
       "Dealer quotes shift with inventory to manage inventory risk."),
    _c("avellaneda_stoikov_2008", "Avellaneda, M., & Stoikov, S.", 2008, "High-frequency trading in a limit order book",
       "Quantitative Finance", "8(3), 217-224", "10.1080/14697680701381228", ["INV"],
       "Inventory-skewed reservation price and optimal spread for a market maker; terminal inventory risk."),
    _c("gueant_lehalle_fernandez_tapia_2013", "Gueant, O., Lehalle, C.-A., & Fernandez-Tapia, J.", 2013,
       "Dealing with the inventory risk: a solution to the market making problem",
       "Mathematics and Financial Economics", "7(4), 477-507", "10.1007/s11579-012-0087-0", ["INV"],
       "Closed-form market-making quotes under inventory limits."),
    _c("easley_kiefer_ohara_paperman_1996", "Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B.", 1996,
       "Liquidity, information, and infrequently traded stocks",
       "The Journal of Finance", "51(4), 1405-1436", "10.1111/j.1540-6261.1996.tb04074.x", ["INV"],
       "Probability of informed trading (PIN) as a measure of adverse-selection risk."),
    _c("easley_lopezdeprado_ohara_2012", "Easley, D., Lopez de Prado, M. M., & O'Hara, M.", 2012,
       "Flow toxicity and liquidity in a high-frequency world",
       "The Review of Financial Studies", "25(5), 1457-1493", "10.1093/rfs/hhs053", ["INV"],
       "Volume-synchronized order-flow toxicity (VPIN); liquidity providers withdraw when flow turns toxic."),
    _c("huang_stoll_1996", "Huang, R. D., & Stoll, H. R.", 1996,
       "Dealer versus auction markets: A paired comparison of execution costs on NASDAQ and the NYSE",
       "Journal of Financial Economics", "41(3), 313-357", "10.1016/0304-405X(95)00867-E", ["INV"],
       "Effective spread = realized spread + price impact; markout-based adverse-selection measurement."),
    _c("hasbrouck_1991", "Hasbrouck, J.", 1991, "Measuring the information content of stock trades",
       "The Journal of Finance", "46(1), 179-207", "10.1111/j.1540-6261.1991.tb03749.x", ["INV"],
       "Permanent price impact of trades as the information component of order flow."),
    # ---------------------------------------------------------------- QUE
    _c("cont_stoikov_talreja_2010", "Cont, R., Stoikov, S., & Talreja, R.", 2010,
       "A stochastic model for order book dynamics", "Operations Research", "58(3), 549-563",
       "10.1287/opre.1090.0780", ["QUE"],
       "Order arrivals and cancellations as queueing processes; fill probabilities depend on the queue."),
    _c("moallemi_yuan_2016", "Moallemi, C. C., & Yuan, K.", 2016,
       "A model for queue position valuation in a limit order book",
       "Working paper, Columbia Business School (SSRN No. 2996221; revised June 2017)", "",
       "10.2139/ssrn.2996221", ["QUE"],
       "Queue position has economic value of the order of the spread; back-of-queue fills are adversely selected.",
       peer_reviewed=False),
    _c("cont_de_larrard_2013", "Cont, R., & de Larrard, A.", 2013, "Price dynamics in a Markovian limit order market",
       "SIAM Journal on Financial Mathematics", "4(1), 1-25", "10.1137/110856605", ["QUE"],
       "Queue depletion at the best quotes drives price changes."),
    _c("huang_lehalle_rosenbaum_2015", "Huang, W., Lehalle, C.-A., & Rosenbaum, M.", 2015,
       "Simulating and analyzing order book data: The queue-reactive model",
       "Journal of the American Statistical Association", "110(509), 107-122",
       "10.1080/01621459.2014.982278", ["QUE"],
       "Order-flow intensities depend on queue sizes; realistic order-book simulation."),
    _c("lo_mackinlay_zhang_2002", "Lo, A. W., MacKinlay, A. C., & Zhang, J.", 2002,
       "Econometric models of limit-order executions", "Journal of Financial Economics", "65(1), 31-71",
       "10.1016/S0304-405X(02)00134-4", ["QUE"],
       "Time-to-fill is highly sensitive to limit price and market conditions; hypothetical fills overstate execution."),
    _c("cont_kukanov_stoikov_2014", "Cont, R., Kukanov, A., & Stoikov, S.", 2014,
       "The price impact of order book events", "Journal of Financial Econometrics", "12(1), 47-88",
       "10.1093/jjfinec/nbt003", ["QUE"],
       "Order-flow imbalance at the best quotes drives short-horizon price changes."),
    _c("parlour_1998", "Parlour, C. A.", 1998, "Price dynamics in limit order markets",
       "The Review of Financial Studies", "11(4), 789-816", "10.1093/rfs/11.4.789", ["QUE"],
       "Queue length and time priority shape order-submission strategies and execution probabilities."),
    # ---------------------------------------------------------------- OVF
    _c("bailey_borwein_lopezdeprado_zhu_2014", "Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J.", 2014,
       "Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample performance",
       "Notices of the American Mathematical Society", "61(5), 458-471", "10.1090/noti1105", ["OVF"],
       "Backtest overfitting is near-certain under undisclosed multiple trials; hold-out discipline is required."),
    _c("bailey_lopezdeprado_2014_dsr", "Bailey, D. H., & Lopez de Prado, M.", 2014,
       "The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and non-normality",
       "The Journal of Portfolio Management", "40(5), 94-107", "10.3905/jpm.2014.40.5.094", ["OVF"],
       "Deflate the best Sharpe ratio for the number of trials and for non-normal returns."),
    _c("bailey_borwein_lopezdeprado_zhu_2017_pbo", "Bailey, D. H., Borwein, J. M., Lopez de Prado, M., & Zhu, Q. J.", 2017,
       "The probability of backtest overfitting", "The Journal of Computational Finance", "20(4), 39-69",
       "10.21314/JCF.2016.322", ["OVF"],
       "Combinatorially symmetric cross-validation (CSCV) estimate of the probability of backtest overfitting."),
    _c("bailey_lopezdeprado_2012_psr", "Bailey, D. H., & Lopez de Prado, M.", 2012, "The Sharpe ratio efficient frontier",
       "The Journal of Risk", "15(2), 3-44", "10.21314/JOR.2012.255", ["OVF"],
       "Probabilistic Sharpe ratio and minimum track-record length."),
    _c("white_2000", "White, H.", 2000, "A reality check for data snooping", "Econometrica", "68(5), 1097-1126",
       "10.1111/1468-0262.00152", ["OVF"], "Bootstrap reality check for the best of many tested models."),
    _c("hansen_2005", "Hansen, P. R.", 2005, "A test for superior predictive ability",
       "Journal of Business & Economic Statistics", "23(4), 365-380", "10.1198/073500105000000063", ["OVF"],
       "SPA test: data-snooping-robust comparison against a benchmark."),
    _c("romano_wolf_2005", "Romano, J. P., & Wolf, M.", 2005, "Stepwise multiple testing as formalized data snooping",
       "Econometrica", "73(4), 1237-1282", "10.1111/j.1468-0262.2005.00615.x", ["OVF"],
       "Step-down control of the familywise error rate across many strategies."),
    _c("harvey_liu_zhu_2016", "Harvey, C. R., Liu, Y., & Zhu, H.", 2016, "...and the cross-section of expected returns",
       "The Review of Financial Studies", "29(1), 5-68", "10.1093/rfs/hhv059", ["OVF"],
       "Multiple-testing-adjusted hurdles (t of about 3) for claimed discoveries."),
    _c("harvey_liu_2015", "Harvey, C. R., & Liu, Y.", 2015, "Backtesting", "The Journal of Portfolio Management",
       "42(1), 13-28", "10.3905/jpm.2015.42.1.013", ["OVF"],
       "Haircut backtested Sharpe ratios for the number of tests performed."),
    _c("harvey_2017", "Harvey, C. R.", 2017, "Presidential address: The scientific outlook in financial economics",
       "The Journal of Finance", "72(4), 1399-1440", "10.1111/jofi.12530", ["OVF", "CLU"],
       "p-hacking incentives; pre-specified hypotheses and Bayesianized p-values."),
    _c("nosek_et_al_2018", "Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T.", 2018,
       "The preregistration revolution", "Proceedings of the National Academy of Sciences", "115(11), 2600-2606",
       "10.1073/pnas.1708274114", ["OVF", "CLU"],
       "Pre-registration separates confirmatory from exploratory analysis; sealed hold-outs."),
    # ---------------------------------------------------------------- PMK
    _c("wolfers_zitzewitz_2004", "Wolfers, J., & Zitzewitz, E.", 2004, "Prediction markets",
       "Journal of Economic Perspectives", "18(2), 107-126", "10.1257/0895330041371321", ["PMK"],
       "Contract design, liquidity, manipulation and efficiency of prediction markets."),
    _c("wolfers_zitzewitz_2006", "Wolfers, J., & Zitzewitz, E.", 2006,
       "Interpreting prediction market prices as probabilities", "NBER Working Paper", "No. 12200", None, ["PMK"],
       "Conditions under which prices approximate mean beliefs; when they do not.",
       url="https://www.nber.org/papers/w12200", peer_reviewed=False),
    _c("manski_2006", "Manski, C. F.", 2006, "Interpreting the predictions of prediction markets",
       "Economics Letters", "91(3), 425-429", "10.1016/j.econlet.2006.01.004", ["PMK"],
       "Equilibrium prices need not equal mean beliefs; price is not probability."),
    _c("snowberg_wolfers_2010", "Snowberg, E., & Wolfers, J.", 2010,
       "Explaining the favorite-long shot bias: Is it risk-love or misperceptions?",
       "Journal of Political Economy", "118(4), 723-746", "10.1086/655844", ["PMK"],
       "Favorite-longshot bias is driven by probability misperception."),
    _c("thaler_ziemba_1988", "Thaler, R. H., & Ziemba, W. T.", 1988,
       "Anomalies: Parimutuel betting markets: Racetracks and lotteries",
       "Journal of Economic Perspectives", "2(2), 161-174", "10.1257/jep.2.2.161", ["PMK"],
       "Documented favorite-longshot bias in betting markets."),
    _c("page_clemen_2013", "Page, L., & Clemen, R. T.", 2013,
       "Do prediction markets produce well-calibrated probability forecasts?",
       "The Economic Journal", "123(568), 491-513", "10.1111/j.1468-0297.2012.02561.x", ["PMK"],
       "Calibration depends on time to expiration; longshot bias in long-dated contracts."),
    _c("rothschild_sethi_2016", "Rothschild, D. M., & Sethi, R.", 2016,
       "Trading strategies and market microstructure: Evidence from a prediction market",
       "The Journal of Prediction Markets", "10(1), 1-29", None, ["PMK"],
       "Trader-level ecology (arbitrageurs, market makers, directional and large traders) in a prediction market.",
       url="https://www.ubplj.org/index.php/jpm/article/view/1179"),
    _c("hanson_2003", "Hanson, R.", 2003, "Combinatorial information market design",
       "Information Systems Frontiers", "5(1), 107-119", "10.1023/A:1022058209073", ["PMK"],
       "Market scoring rules (LMSR): automated market makers for thin prediction markets."),
    _c("berg_forsythe_nelson_rietz_2008", "Berg, J., Forsythe, R., Nelson, F., & Rietz, T.", 2008,
       "Results from a dozen years of election futures markets research",
       "Handbook of Experimental Economics Results (Vol. 1), Elsevier", "742-751",
       "10.1016/S1574-0722(07)00080-7", ["PMK"],
       "Accuracy and trader behavior in the Iowa Electronic Markets.", peer_reviewed=False),
    _c("burgi_deng_whelan_2025", "Burgi, C., Deng, W., & Whelan, K.", 2025,
       "Makers and takers: The economics of the Kalshi prediction market",
       "CEPR Discussion Paper No. 20631 / UCD Centre for Economic Research WP25/19", "", None, ["PMK"],
       "Maker and taker returns differ systematically on Kalshi; favorite-longshot pattern by side.",
       url="https://www.ucd.ie/economics/t4media/WP2025_19.pdf", peer_reviewed=False),
    # ---------------------------------------------------------------- CLU
    _c("cameron_gelbach_miller_2011", "Cameron, A. C., Gelbach, J. B., & Miller, D. L.", 2011,
       "Robust inference with multiway clustering", "Journal of Business & Economic Statistics",
       "29(2), 238-249", "10.1198/jbes.2010.07136", ["CLU"],
       "Multi-way cluster-robust variance: V = V_A + V_B - V_AB."),
    _c("cameron_gelbach_miller_2008", "Cameron, A. C., Gelbach, J. B., & Miller, D. L.", 2008,
       "Bootstrap-based improvements for inference with clustered errors",
       "The Review of Economics and Statistics", "90(3), 414-427", "10.1162/rest.90.3.414", ["CLU"],
       "Cluster bootstrap (incl. wild cluster bootstrap-t) for few clusters."),
    _c("cameron_miller_2015", "Cameron, A. C., & Miller, D. L.", 2015,
       "A practitioner's guide to cluster-robust inference", "Journal of Human Resources", "50(2), 317-372",
       "10.3368/jhr.50.2.317", ["CLU"], "Choosing cluster dimensions; few-clusters problems."),
    _c("petersen_2009", "Petersen, M. A.", 2009,
       "Estimating standard errors in finance panel data sets: Comparing approaches",
       "The Review of Financial Studies", "22(1), 435-480", "10.1093/rfs/hhn053", ["CLU"],
       "Firm (entity) and time effects in finance panels; when to cluster on each."),
    _c("thompson_2011", "Thompson, S. B.", 2011,
       "Simple formulas for standard errors that cluster by both firm and time",
       "Journal of Financial Economics", "99(1), 1-10", "10.1016/j.jfineco.2010.08.016", ["CLU"],
       "Two-way (entity x time) clustered standard errors in finance."),
    _c("mackinnon_nielsen_webb_2021", "MacKinnon, J. G., Nielsen, M. O., & Webb, M. D.", 2021,
       "Wild bootstrap and asymptotic inference with multiway clustering",
       "Journal of Business & Economic Statistics", "39(2), 505-519", "10.1080/07350015.2019.1677473", ["CLU"],
       "Multiway wild bootstrap; compare one-way and two-way inference."),
    _c("mackinnon_nielsen_webb_2023", "MacKinnon, J. G., Nielsen, M. O., & Webb, M. D.", 2023,
       "Cluster-robust inference: A guide to empirical practice", "Journal of Econometrics", "232(2), 272-299",
       "10.1016/j.jeconom.2022.04.001", ["CLU"], "Current best practice for cluster-robust inference."),
    _c("menzel_2021", "Menzel, K.", 2021, "Bootstrap with cluster-dependence in two or more dimensions",
       "Econometrica", "89(5), 2143-2188", "10.3982/ECTA15383", ["CLU"],
       "Validity conditions for bootstraps under multiway cluster dependence."),
    _c("davezies_dhaultfoeuille_guyonvarch_2021", "Davezies, L., D'Haultfoeuille, X., & Guyonvarch, Y.", 2021,
       "Empirical process results for exchangeable arrays", "The Annals of Statistics", "49(2), 845-862",
       "10.1214/20-AOS1981", ["CLU"], "Asymptotic validity of the pigeonhole bootstrap for multiway arrays."),
    _c("owen_2007", "Owen, A. B.", 2007, "The pigeonhole bootstrap", "The Annals of Applied Statistics",
       "1(2), 386-411", "10.1214/07-AOAS122", ["CLU"],
       "Resample rows and columns independently for crossed random-effects data."),
    _c("efron_1979", "Efron, B.", 1979, "Bootstrap methods: Another look at the jackknife", "The Annals of Statistics",
       "7(1), 1-26", "10.1214/aos/1176344552", ["CLU"], "The nonparametric bootstrap."),
    _c("politis_romano_1994", "Politis, D. N., & Romano, J. P.", 1994, "The stationary bootstrap",
       "Journal of the American Statistical Association", "89(428), 1303-1313",
       "10.1080/01621459.1994.10476870", ["CLU"], "Random-length block bootstrap for dependent series."),
    _c("kunsch_1989", "Kunsch, H. R.", 1989, "The jackknife and the bootstrap for general stationary observations",
       "The Annals of Statistics", "17(3), 1217-1241", "10.1214/aos/1176347265", ["CLU"],
       "Moving-block bootstrap for serially dependent data."),
)

REGISTRY: dict[str, Citation] = {c.key: c for c in _ENTRIES}
CITATION_KEYS: tuple[str, ...] = tuple(sorted(REGISTRY))

if len(REGISTRY) != len(_ENTRIES):  # pragma: no cover - guarded by tests
    raise RuntimeError("duplicate citation keys in registry")


def get(key: str) -> Citation:
    try:
        return REGISTRY[key]
    except KeyError as exc:
        raise KeyError(f"unknown citation key {key!r}; cite only registry keys") from exc


def bibliography(keys: list[str] | tuple[str, ...] | None = None) -> str:
    """Render references for ``keys`` (all keys when None), one per line, with their key."""
    selected = CITATION_KEYS if keys is None else tuple(dict.fromkeys(keys))
    return "\n".join(f"[{k}] {get(k).reference()}" for k in selected)
