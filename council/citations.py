"""Vetted citation registry for the pm-maker model council (COUNCIL_SPEC section 5).

Every ``academic_basis`` entry in a council review or adjudication must cite
one of the keys below or the literal ``UNKNOWN`` (the JSON schemas enumerate
them), so a model cannot invent a source.

Provenance: every DOI was resolved against the Crossref REST API, and the
works COUNCIL_SPEC section 5 names were checked a second time against
publisher pages and full texts on 2026-12-10 (``spec_named=True``). Fields
follow the version of record; ``year`` is the print issue and
``online_first`` the earlier online year where they differ. ``peer_reviewed``
is False for working papers, handbook chapters and the editor-reviewed
Journal of Economic Perspectives. ``caveat`` records scope limits the
verification found, including two places where COUNCIL_SPEC's own wording is
inaccurate or loose:

* "Moallemi & Yuan (2017), *The Value of Queue Position in Limit Order
  Books*" matches no paper. The citable record is the SSRN working paper
  *A model for queue position valuation in a limit order book* (written
  December 2016, posted July 2017); a 2014 conference talk had the similar
  singular title.
* "Bailey, Borwein, López de Prado & Zhu (2014) (*Deflated Sharpe Ratio* /
  *Pseudo-Mathematics...*)" merges two papers: the Notices of the AMS article
  does not define the DSR; Bailey & López de Prado (2014, JPM) does.
* Avellaneda & Stoikov (2008): the inventory skew vanishes as the time left,
  (T - t), goes to 0, not as the horizon T goes to 0.
* Berg & Rietz: the version of record is the January 2019 issue (online 2018),
  and the paper reports NO favorite-longshot bias in the Iowa Electronic
  Markets; at intermediate horizons it finds the reverse, overconfident
  pattern. It is a counterexample to a universal longshot bias, not evidence
  for one.
"""

from __future__ import annotations

from dataclasses import dataclass

# The five literature mandates of COUNCIL_SPEC section 5, keyed by the review domain they audit.
FAMILIES: dict[str, str] = {
    "adverse_selection_inventory": "M1 Adverse selection, toxicity & inventory skew",
    "queue_priority_fill_realism": "M2 Queue priority & adverse fill conditioning",
    "multiple_testing_selection_bias": "M3 Multiple testing, selection bias & false discovery control",
    "prediction_market_microstructure": "M4 Prediction-market microstructure & binary settlement jumps",
    "clustered_dependent_inference": "M5 Clustered & dependent time-series inference",
}
M1, M2, M3, M4, M5 = FAMILIES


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
    use: str            # what the council relies on this source for (one line)
    spec_named: bool = False   # named explicitly in COUNCIL_SPEC section 5
    online_first: int | None = None
    caveat: str = ""    # scope limits: what the source does NOT show

    def reference(self) -> str:
        """One-line APA-style reference."""
        where = f"{self.venue}, {self.locator}" if self.locator else self.venue
        link = f" https://doi.org/{self.doi}" if self.doi else (f" {self.url}" if self.url else "")
        online = f" (online {self.online_first})" if self.online_first and self.online_first != self.year else ""
        flag = "" if self.peer_reviewed else " [not peer-reviewed]"
        return f"{self.authors} ({self.year}){online}. {self.title}. {where}.{link}{flag}"


def _c(key, authors, year, title, venue, locator, doi, families, use, *, url=None, peer_reviewed=True,
       spec_named=False, online_first=None, caveat=""):
    return Citation(key, authors, year, title, venue, locator, doi, url, peer_reviewed, tuple(families), use,
                    spec_named, online_first, caveat)


_ENTRIES: tuple[Citation, ...] = (
    # ------------------------------------------------------------ M1 adverse selection, toxicity, inventory
    _c("glosten_milgrom_1985", "Glosten, L. R., & Milgrom, P. R.", 1985,
       "Bid, ask and transaction prices in a specialist market with heterogeneously informed traders",
       "Journal of Financial Economics", "14(1), 71-100", "10.1016/0304-405X(85)90044-3", [M1, M2],
       "Quotes are conditional expectations (ask = E[V | buy], bid = E[V | sell]); a zero-profit specialist facing "
       "informed and uninformed traders quotes a positive spread from adverse selection alone, so a fill is news.",
       spec_named=True,
       caveat="Sequential one-unit trades, risk-neutral competitive specialist, no inventory cost; the word "
              "'toxicity' is later usage (Easley, López de Prado & O'Hara 2012)."),
    _c("ho_stoll_1981", "Ho, T., & Stoll, H. R.", 1981,
       "Optimal dealer pricing under transactions and return uncertainty",
       "Journal of Financial Economics", "9(1), 47-73", "10.1016/0304-405X(81)90020-9", [M1],
       "Single dealer facing Poisson order arrival and diffusion return risk sets bid/ask as functions of "
       "inventory, return variance and arrival rates: quotes shift against inventory.",
       spec_named=True,
       caveat="Inventory and transaction-timing risk only: informed trading is explicitly not modelled, so do not "
              "cite it for adverse selection."),
    _c("avellaneda_stoikov_2008", "Avellaneda, M., & Stoikov, S.", 2008, "High-frequency trading in a limit order book",
       "Quantitative Finance", "8(3), 217-224", "10.1080/14697680701381228", [M1],
       "Reservation price r = s - q*gamma*sigma^2*(T - t) skews quotes against inventory q; the inventory terms of "
       "the reservation price and of the spread shrink linearly as the time remaining (T - t) goes to 0.",
       spec_named=True,
       caveat="The limit is time remaining (T - t) -> 0, not T -> 0. Inventory risk only (no adverse selection); "
              "Brownian mid with terminal liquidation at the mid, so it does not capture a binary contract's jump "
              "to 0 or 1 at settlement."),
    _c("kyle_1985", "Kyle, A. S.", 1985, "Continuous auctions and insider trading",
       "Econometrica", "53(6), 1315-1335", "10.2307/1913210", [M1],
       "Price impact of informed order flow; informed traders hide in noise flow."),
    _c("gueant_lehalle_fernandez_tapia_2013", "Guéant, O., Lehalle, C.-A., & Fernandez-Tapia, J.", 2013,
       "Dealing with the inventory risk: a solution to the market making problem",
       "Mathematics and Financial Economics", "7(4), 477-507", "10.1007/s11579-012-0087-0", [M1],
       "Closed-form market-making quotes under inventory limits."),
    _c("easley_kiefer_ohara_paperman_1996", "Easley, D., Kiefer, N. M., O'Hara, M., & Paperman, J. B.", 1996,
       "Liquidity, information, and infrequently traded stocks",
       "The Journal of Finance", "51(4), 1405-1436", "10.1111/j.1540-6261.1996.tb04074.x", [M1],
       "Probability of informed trading (PIN) as a measure of adverse-selection risk."),
    _c("easley_lopezdeprado_ohara_2012", "Easley, D., López de Prado, M. M., & O'Hara, M.", 2012,
       "Flow toxicity and liquidity in a high-frequency world",
       "The Review of Financial Studies", "25(5), 1457-1493", "10.1093/rfs/hhs053", [M1],
       "Order-flow toxicity (VPIN); liquidity providers withdraw when flow turns toxic."),
    _c("huang_stoll_1996", "Huang, R. D., & Stoll, H. R.", 1996,
       "Dealer versus auction markets: A paired comparison of execution costs on NASDAQ and the NYSE",
       "Journal of Financial Economics", "41(3), 313-357", "10.1016/0304-405X(95)00867-E", [M1],
       "Effective spread = realized spread + price impact; markout-based measurement of adverse selection."),
    _c("hasbrouck_1991", "Hasbrouck, J.", 1991, "Measuring the information content of stock trades",
       "The Journal of Finance", "46(1), 179-207", "10.1111/j.1540-6261.1991.tb03749.x", [M1],
       "Permanent price impact of trades as the information component of order flow."),
    # ------------------------------------------------------------ M2 queue priority, fill conditioning
    _c("cont_stoikov_talreja_2010", "Cont, R., Stoikov, S., & Talreja, R.", 2010,
       "A stochastic model for order book dynamics", "Operations Research", "58(3), 549-563",
       "10.1287/opre.1090.0780", [M2],
       "Queueing (continuous-time Markov) model of the book: the probability that a resting order executes before "
       "the mid moves depends on the queue ahead of it and on cancellations ahead.",
       spec_named=True,
       caveat="Independent Poisson flows and unit orders; fill probabilities are model outputs, not validated on "
              "prediction-market data."),
    _c("moallemi_yuan_2016", "Moallemi, C. C., & Yuan, K.", 2016,
       "A model for queue position valuation in a limit order book",
       "SSRN working paper, Columbia Business School Research Paper No. 17-70", "SSRN 2996221",
       "10.2139/ssrn.2996221", [M2],
       "Value of a resting order = fill probability x (spread premium - adverse-selection cost); both depend on "
       "queue position, and adverse selection rises toward the back of the queue.",
       spec_named=True, online_first=2017, peer_reviewed=False,
       caveat="The spec's 'Moallemi & Yuan (2017), The Value of Queue Position in Limit Order Books' matches no "
              "paper; this working paper (written Dec 2016, posted Jul 2017) is the citable record. Unrefereed; "
              "evidence is from large-tick US equities."),
    _c("cont_de_larrard_2013", "Cont, R., & de Larrard, A.", 2013, "Price dynamics in a Markovian limit order market",
       "SIAM Journal on Financial Mathematics", "4(1), 1-25", "10.1137/110856605", [M2],
       "Queue depletion at the best quotes drives price changes."),
    _c("huang_lehalle_rosenbaum_2015", "Huang, W., Lehalle, C.-A., & Rosenbaum, M.", 2015,
       "Simulating and analyzing order book data: The queue-reactive model",
       "Journal of the American Statistical Association", "110(509), 107-122",
       "10.1080/01621459.2014.982278", [M2],
       "Order-flow intensities depend on queue sizes; realistic order-book simulation."),
    _c("lo_mackinlay_zhang_2002", "Lo, A. W., MacKinlay, A. C., & Zhang, J.", 2002,
       "Econometric models of limit-order executions", "Journal of Financial Economics", "65(1), 31-71",
       "10.1016/S0304-405X(02)00134-4", [M2],
       "Time-to-fill is highly sensitive to limit price and conditions; hypothetical fills overstate execution."),
    _c("cont_kukanov_stoikov_2014", "Cont, R., Kukanov, A., & Stoikov, S.", 2014,
       "The price impact of order book events", "Journal of Financial Econometrics", "12(1), 47-88",
       "10.1093/jjfinec/nbt003", [M2],
       "Order-flow imbalance at the best quotes drives short-horizon price changes."),
    _c("parlour_1998", "Parlour, C. A.", 1998, "Price dynamics in limit order markets",
       "The Review of Financial Studies", "11(4), 789-816", "10.1093/rfs/11.4.789", [M2],
       "Queue length and time priority shape order submission and execution probabilities."),
    # ------------------------------------------------------------ M3 multiple testing, selection bias
    _c("bailey_borwein_lopezdeprado_zhu_2014", "Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J.",
       2014,
       "Pseudo-mathematics and financial charlatanism: The effects of backtest overfitting on out-of-sample "
       "performance",
       "Notices of the American Mathematical Society", "61(5), 458-471", "10.1090/noti1105", [M3],
       "The expected maximum in-sample Sharpe ratio grows with the number of skill-less trials (minimum backtest "
       "length); selecting the best of many configurations yields near-zero or negative out-of-sample performance.",
       spec_named=True,
       caveat="Does not define the Deflated Sharpe Ratio: cite bailey_lopezdeprado_2014_dsr for the DSR."),
    _c("bailey_lopezdeprado_2014_dsr", "Bailey, D. H., & López de Prado, M.", 2014,
       "The deflated Sharpe ratio: Correcting for selection bias, backtest overfitting, and non-normality",
       "The Journal of Portfolio Management", "40(5), 94-107", "10.3905/jpm.2014.40.5.094", [M3],
       "DSR = probabilistic Sharpe ratio evaluated at the expected maximum Sharpe of N independent zero-skill "
       "trials; needs N, the variance of the trials' Sharpe ratios, sample length, skewness and kurtosis.",
       spec_named=True,
       caveat="The trial count is the number of INDEPENDENT trials (estimate it from the trials' correlation); "
              "DSR is a probability, not a haircut Sharpe ratio."),
    _c("bailey_borwein_lopezdeprado_zhu_2017_pbo", "Bailey, D. H., Borwein, J. M., López de Prado, M., & Zhu, Q. J.",
       2017, "The probability of backtest overfitting", "The Journal of Computational Finance", "20(4), 39-69",
       "10.21314/JCF.2016.322", [M3],
       "Combinatorially symmetric cross-validation (CSCV) estimate of the probability of backtest overfitting: the "
       "probability that the in-sample best of N configurations ranks below the median out of sample.",
       online_first=2016),
    _c("bailey_lopezdeprado_2012_psr", "Bailey, D. H., & López de Prado, M.", 2012, "The Sharpe ratio efficient frontier",
       "The Journal of Risk", "15(2), 3-44", "10.21314/JOR.2012.255", [M3],
       "Probabilistic Sharpe ratio and minimum track-record length."),
    _c("white_2000", "White, H.", 2000, "A reality check for data snooping", "Econometrica", "68(5), 1097-1126",
       "10.1111/1468-0262.00152", [M3], "Bootstrap reality check for the best of many tested models."),
    _c("hansen_2005", "Hansen, P. R.", 2005, "A test for superior predictive ability",
       "Journal of Business & Economic Statistics", "23(4), 365-380", "10.1198/073500105000000063", [M3],
       "SPA test: data-snooping-robust comparison against a benchmark."),
    _c("romano_wolf_2005", "Romano, J. P., & Wolf, M.", 2005, "Stepwise multiple testing as formalized data snooping",
       "Econometrica", "73(4), 1237-1282", "10.1111/j.1468-0262.2005.00615.x", [M3],
       "Step-down control of the familywise error rate across many strategies."),
    _c("harvey_liu_zhu_2016", "Harvey, C. R., Liu, Y., & Zhu, H.", 2016, "… and the cross-section of expected returns",
       "The Review of Financial Studies", "29(1), 5-68", "10.1093/rfs/hhv059", [M3],
       "Multiple-testing framework (Bonferroni/Holm for FWER, BHY for FDR) with historical cutoffs; headline: a "
       "new cross-sectional factor needs t > 3.0. The authors argue many published factors are likely false "
       "discoveries (80 to 158 of 296, depending on the method).",
       spec_named=True, online_first=2015,
       caveat="The t > 3.0 hurdle is for cross-sectional equity factors; cutoffs vary with method and error-rate "
              "target."),
    _c("harvey_liu_2015", "Harvey, C. R., & Liu, Y.", 2015, "Backtesting", "The Journal of Portfolio Management",
       "42(1), 13-28", "10.3905/jpm.2015.42.1.013", [M3],
       "Haircut backtested Sharpe ratios for the number of tests performed."),
    _c("harvey_2017", "Harvey, C. R.", 2017, "Presidential address: The scientific outlook in financial economics",
       "The Journal of Finance", "72(4), 1399-1440", "10.1111/jofi.12530", [M3, M5],
       "p-hacking incentives; pre-specified hypotheses and Bayesianized p-values."),
    _c("nosek_et_al_2018", "Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T.", 2018,
       "The preregistration revolution", "Proceedings of the National Academy of Sciences", "115(11), 2600-2606",
       "10.1073/pnas.1708274114", [M3, M5],
       "Pre-registration separates confirmatory from exploratory analysis; sealed hold-outs."),
    # ------------------------------------------------------------ M4 prediction-market microstructure
    _c("wolfers_zitzewitz_2004", "Wolfers, J., & Zitzewitz, E.", 2004, "Prediction markets",
       "Journal of Economic Perspectives", "18(2), 107-126", "10.1257/0895330041371321", [M4],
       "Survey: winner-take-all (binary) prices read as risk-neutral probabilities; contract and market design; "
       "forecasts fairly accurate against benchmarks; illustrative longshot overpricing.",
       spec_named=True, peer_reviewed=False,
       caveat="Editor-reviewed survey journal; its favorite-longshot evidence is a brief illustration."),
    _c("wolfers_zitzewitz_2006", "Wolfers, J., & Zitzewitz, E.", 2006,
       "Interpreting prediction market prices as probabilities", "NBER Working Paper", "No. 12200",
       "10.3386/w12200", [M4],
       "Binary prices equal traders' mean beliefs under log utility (or symmetric demand and beliefs); otherwise "
       "small biases that grow near 0 or 1 and with dispersed beliefs (low risk aversion biases prices toward "
       "0.50, a favorite-longshot pattern).",
       spec_named=True, peer_reviewed=False,
       caveat="Unrefereed working paper; maps prices to mean SUBJECTIVE beliefs, not objective probabilities."),
    _c("manski_2006", "Manski, C. F.", 2006, "Interpreting the predictions of prediction markets",
       "Economics Letters", "91(3), 425-429", "10.1016/j.econlet.2006.01.004", [M4],
       "With risk-neutral price-taking traders and heterogeneous beliefs, a binary price only partially identifies "
       "mean belief (an interval whose midpoint is the price): price need not equal mean belief.",
       spec_named=True,
       caveat="About subjective beliefs under a specific model; silent on spreads, fees and settlement jumps."),
    _c("berg_rietz_2018", "Berg, J. E., & Rietz, T. A.", 2019,
       "Longshots, overconfidence and efficiency on the Iowa Electronic Market",
       "International Journal of Forecasting", "35(1), 271-287", "10.1016/j.ijforecast.2018.03.004", [M4],
       "Iowa Electronic Market binary contracts (no trading fees) show NO favorite-longshot bias. Prices are "
       "unbiased only at the shortest horizons (about one day); at intermediate horizons a transitory "
       "overconfidence pattern appears (cheap contracts underpriced, dear ones overpriced), concentrated in "
       "very low-priced contracts.",
       spec_named=True, online_first=2018,
       caveat="Two small-stakes academic IEM markets with no fees and no transaction-cost model: a counterexample "
              "to a universal longshot bias, not evidence for one. The spec cites the 2018 online year; the "
              "version of record is the January 2019 issue."),
    _c("snowberg_wolfers_2010", "Snowberg, E., & Wolfers, J.", 2010,
       "Explaining the favorite–long shot bias: Is it risk-love or misperceptions?",
       "Journal of Political Economy", "118(4), 723-746", "10.1086/655844", [M4],
       "Favorite-longshot bias in racetrack betting is better explained by probability misperception."),
    _c("thaler_ziemba_1988", "Thaler, R. H., & Ziemba, W. T.", 1988,
       "Anomalies: Parimutuel betting markets: Racetracks and lotteries",
       "Journal of Economic Perspectives", "2(2), 161-174", "10.1257/jep.2.2.161", [M4],
       "Documented favorite-longshot bias in betting markets.", peer_reviewed=False),
    _c("page_clemen_2013", "Page, L., & Clemen, R. T.", 2013,
       "Do prediction markets produce well-calibrated probability forecasts?",
       "The Economic Journal", "123(568), 491-513", "10.1111/j.1468-0297.2012.02561.x", [M4],
       "Prediction-market calibration depends on time to expiration: a favorite-longshot bias in contracts far "
       "from expiry, well calibrated close to it."),
    _c("rothschild_sethi_2016", "Rothschild, D. M., & Sethi, R.", 2016,
       "Trading strategies and market microstructure: Evidence from a prediction market",
       "The Journal of Prediction Markets", "10(1), 1-29", None, [M4],
       "Trader-level ecology (arbitrageurs, market makers, directional traders) in a prediction market.",
       url="https://www.ubplj.org/index.php/jpm/article/view/1179"),
    _c("hanson_2003", "Hanson, R.", 2003, "Combinatorial information market design",
       "Information Systems Frontiers", "5(1), 107-119", "10.1023/A:1022058209073", [M4],
       "Market scoring rules (LMSR): automated market makers for thin prediction markets."),
    _c("berg_forsythe_nelson_rietz_2008", "Berg, J., Forsythe, R., Nelson, F., & Rietz, T.", 2008,
       "Results from a dozen years of election futures markets research",
       "Handbook of Experimental Economics Results (Vol. 1), Elsevier", "742-751",
       "10.1016/S1574-0722(07)00080-7", [M4],
       "Accuracy and trader behaviour in the Iowa Electronic Markets.", peer_reviewed=False),
    _c("burgi_deng_whelan_2025", "Burgi, C., Deng, W., & Whelan, K.", 2025,
       "Makers and takers: The economics of the Kalshi prediction market",
       "CEPR Discussion Paper No. 20631 / UCD Centre for Economic Research WP25/19", "", None, [M4],
       "Maker and taker returns differ systematically on Kalshi; favorite-longshot pattern by side.",
       url="https://www.ucd.ie/economics/t4media/WP2025_19.pdf", peer_reviewed=False),
    # ------------------------------------------------------------ M5 clustered and dependent inference
    _c("cameron_gelbach_miller_2011", "Cameron, A. C., Gelbach, J. B., & Miller, D. L.", 2011,
       "Robust inference with multiway clustering", "Journal of Business & Economic Statistics",
       "29(2), 238-249", "10.1198/jbes.2010.07136", [M5],
       "Multi-way cluster-robust variance by inclusion-exclusion (two-way: V = V_A + V_B - V_AB), for errors "
       "correlated within each of several non-nested dimensions (e.g. event and date).",
       spec_named=True,
       caveat="Asymptotics in the number of clusters per dimension; few clusters need small-sample corrections "
              "or a wild cluster bootstrap (Cameron, Gelbach & Miller 2008)."),
    _c("politis_romano_1994", "Politis, D. N., & Romano, J. P.", 1994, "The stationary bootstrap",
       "Journal of the American Statistical Association", "89(428), 1303-1313",
       "10.1080/01621459.1994.10476870", [M5],
       "Resamples blocks of geometrically distributed length (mean block length 1/p) so the resampled series is "
       "stationary; valid for weakly dependent stationary series.",
       spec_named=True,
       caveat="Needs stationarity and weak dependence; the mean block length must grow with the sample and should "
              "be justified."),
    _c("cameron_gelbach_miller_2008", "Cameron, A. C., Gelbach, J. B., & Miller, D. L.", 2008,
       "Bootstrap-based improvements for inference with clustered errors",
       "The Review of Economics and Statistics", "90(3), 414-427", "10.1162/rest.90.3.414", [M5],
       "Cluster bootstrap (incl. wild cluster bootstrap-t) for few clusters."),
    _c("cameron_miller_2015", "Cameron, A. C., & Miller, D. L.", 2015,
       "A practitioner's guide to cluster-robust inference", "Journal of Human Resources", "50(2), 317-372",
       "10.3368/jhr.50.2.317", [M5], "Choosing cluster dimensions; few-clusters problems."),
    _c("petersen_2009", "Petersen, M. A.", 2009,
       "Estimating standard errors in finance panel data sets: Comparing approaches",
       "The Review of Financial Studies", "22(1), 435-480", "10.1093/rfs/hhn053", [M5],
       "Entity and time effects in finance panels; when to cluster on each."),
    _c("thompson_2011", "Thompson, S. B.", 2011,
       "Simple formulas for standard errors that cluster by both firm and time",
       "Journal of Financial Economics", "99(1), 1-10", "10.1016/j.jfineco.2010.08.016", [M5],
       "Two-way (entity x time) clustered standard errors in finance."),
    _c("mackinnon_nielsen_webb_2021", "MacKinnon, J. G., Nielsen, M. O., & Webb, M. D.", 2021,
       "Wild bootstrap and asymptotic inference with multiway clustering",
       "Journal of Business & Economic Statistics", "39(2), 505-519", "10.1080/07350015.2019.1677473", [M5],
       "Multiway wild bootstrap; compare one-way and two-way inference."),
    _c("mackinnon_nielsen_webb_2023", "MacKinnon, J. G., Nielsen, M. O., & Webb, M. D.", 2023,
       "Cluster-robust inference: A guide to empirical practice", "Journal of Econometrics", "232(2), 272-299",
       "10.1016/j.jeconom.2022.04.001", [M5], "Current best practice for cluster-robust inference."),
    _c("menzel_2021", "Menzel, K.", 2021, "Bootstrap with cluster-dependence in two or more dimensions",
       "Econometrica", "89(5), 2143-2188", "10.3982/ECTA15383", [M5],
       "Validity conditions for bootstraps under multiway cluster dependence."),
    _c("davezies_dhaultfoeuille_guyonvarch_2021", "Davezies, L., D'Haultfœuille, X., & Guyonvarch, Y.", 2021,
       "Empirical process results for exchangeable arrays", "The Annals of Statistics", "49(2), 845-862",
       "10.1214/20-AOS1981", [M5], "Asymptotic validity of the pigeonhole bootstrap for multiway arrays."),
    _c("owen_2007", "Owen, A. B.", 2007, "The pigeonhole bootstrap", "The Annals of Applied Statistics",
       "1(2), 386-411", "10.1214/07-AOAS122", [M5],
       "Resample rows and columns independently for crossed random-effects data."),
    _c("efron_1979", "Efron, B.", 1979, "Bootstrap methods: Another look at the jackknife", "The Annals of Statistics",
       "7(1), 1-26", "10.1214/aos/1176344552", [M5],
       "The nonparametric (i.i.d.) bootstrap.",
       caveat="Assumes i.i.d. draws: invalid across correlated brackets of one event or serially dependent days."),
    _c("kunsch_1989", "Künsch, H. R.", 1989, "The jackknife and the bootstrap for general stationary observations",
       "The Annals of Statistics", "17(3), 1217-1241", "10.1214/aos/1176347265", [M5],
       "Moving-block bootstrap for serially dependent data."),
)

REGISTRY: dict[str, Citation] = {c.key: c for c in _ENTRIES}
CITATION_KEYS: tuple[str, ...] = tuple(sorted(REGISTRY))

if len(REGISTRY) != len(_ENTRIES):  # pragma: no cover - guarded by tests
    raise RuntimeError("duplicate citation keys in registry")
if any(f not in FAMILIES for c in _ENTRIES for f in c.families):  # pragma: no cover - guarded by tests
    raise RuntimeError("citation tagged with an unknown family")


def get(key: str) -> Citation:
    try:
        return REGISTRY[key]
    except KeyError as exc:
        raise KeyError(f"unknown citation key {key!r}; cite only registry keys") from exc


def keys_for(family: str, *, spec_named: bool | None = None) -> tuple[str, ...]:
    """Registry keys tagged with ``family`` (in registry order), optionally only the spec-named ones."""
    return tuple(c.key for c in _ENTRIES
                 if family in c.families and (spec_named is None or c.spec_named == spec_named))


def bibliography(keys: list[str] | tuple[str, ...] | None = None) -> str:
    """Render references for ``keys`` (all keys when None), one per line, with their key."""
    selected = CITATION_KEYS if keys is None else tuple(dict.fromkeys(keys))
    return "\n".join(f"[{k}] {get(k).reference()}" for k in selected)
