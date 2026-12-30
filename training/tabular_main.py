
# ============================================================================ TabICL main (appended to the pipeline's feature code)
if __name__ == "__main__":
    MODE = "__MODE__"
    if MODE != "tree_st":
        import torch
        from tabicl import TabICLClassifier
        DEV = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        DEV = "cpu"
    log("device", DEV)
    tr_w, raw23 = load_train()
    te_w = load_test()
    lookup = match_train23(te_w, raw23)
    for w in te_w:
        if w["session"] == "test_3":
            w["session"] = "test_3a" if w["action_id"] in lookup else "test_3b"
    # all crop positions are kept (augmentation); centre windows (shift 0) are the reference + evaluation set
    Xtr, mtr = featurize(tr_w); Xte, mte = featurize(te_w)
    feats = list(Xtr.columns)
    c0 = (mtr["shift"] == 0).values
    Ttr = tangent_features(tr_w, mtr.session.values, c0)
    Tte = tangent_features(te_w, mte.session.values, np.ones(len(te_w), bool))
    tr = pd.concat([Xtr, mtr], axis=1); te = pd.concat([Xte, mte], axis=1)
    Ztr = session_norm(tr, feats, pd.Series(c0, index=tr.index))
    Zte = session_norm(te, feats, pd.Series(True, index=te.index))
    core = [f"z_lrms{i}" for i in range(8)] + [f"z_lrel{i}" for i in range(8)] + [c for c in Ztr.columns if c.startswith("z_corr")]
    mu_r, sd_r = tr.loc[c0, feats].mean(), tr.loc[c0, feats].std() + 1e-9
    Rtr, Rte = ((tr[feats] - mu_r) / sd_r).values, ((te[feats] - mu_r) / sd_r).values
    FS_ = {"full": (np.hstack([Ztr.values, Ttr.values]), np.hstack([Zte.values, Tte.values])),
           "core": (np.hstack([Ztr[core].values, Ttr.values]), np.hstack([Zte[core].values, Tte.values])),
           "fullraw": (np.hstack([Ztr.values, Ttr.values, Rtr]), np.hstack([Zte.values, Tte.values, Rte]))}
    FS_ = {k: (np.nan_to_num(a).clip(-6, 6).astype(np.float32), np.nan_to_num(b).clip(-6, 6).astype(np.float32)) for k, (a, b) in FS_.items()}
    y = tr.label.map(CIDX).values; sess = tr.session.values
    sc = [f"lraw{i}" for i in range(8)] + [f"lrms{i}" for i in range(8)] + [x for x in feats if x.startswith("corr")] + [f"mnf{i}" for i in range(8)]
    sig = pd.concat([tr.groupby("session")[sc].median(), te.groupby("session")[sc].median()])
    S = (sig - sig.mean()) / sig.std()
    D = pd.DataFrame(pairwise_distances(S), index=S.index, columns=S.index)
    trs = [s for s in D.index if s.startswith("train")]
    ONLY_TABPFN = MODE == "tabpfn"
    # config = (feature set, number of twin sessions or None=all, n_estimators, use augmented crops)
    CFGS = {
        "tabpfn": {},
        "tabicl_tx": {},
        "tabicl4": {},
        "tabicl_tx2": {},
        "tree_st": {},
        "tabicl": {"icl_k3_full": ("full", 3, 8, False), "icl_k4_full": ("full", 4, 8, False), "icl_k8_full": ("full", 8, 8, False),
                   "icl_k10_full": ("full", 10, 8, False), "icl_k6_core": ("core", 6, 8, False), "icl_k6_full_n32": ("full", 6, 32, False)},
        "tabicl3": {"icl3_k10_n32": ("full", 10, 32, False), "icl3_k12_n32": ("full", 12, 32, False), "icl3_k15_n32": ("full", 15, 32, False),
                    "icl3_k10_n32_aug": ("full", 10, 32, True), "icl3_k10_n32_raw": ("fullraw", 10, 32, False)},
    }
    CFG = dict(CFGS[MODE])
    NEST = 1 if SMOKE else 8
    # TabPFN: API key comes from a Kaggle Secret named TABPFN_TOKEN (never stored in code)
    TabPFNClassifier = None
    try:
        if not ONLY_TABPFN:
            raise RuntimeError("TabICL sweep run")
        # Prefer TabPFN 2.0.9: open v2 weights from Hugging Face, no API key needed.
        _sp.run([_sys.executable, "-m", "pip", "install", "-q", "tabpfn==2.0.9"], check=False)
        try:
            from tabpfn import TabPFNClassifier as _T
            _probe = _T(device=DEV, ignore_pretraining_limits=True); _probe.fit(FS_["full"][0][:200], y[:200]); _probe.predict_proba(FS_["full"][0][:5])
            log("TabPFN 2.0.9 (open weights) OK")
        except Exception as e0:
            log("TabPFN 2.0.9 failed:", type(e0).__name__, str(e0)[:300], "-> trying latest with secret")
            from kaggle_secrets import UserSecretsClient
            os.environ["TABPFN_TOKEN"] = UserSecretsClient().get_secret("TABPFN_TOKEN")
            _sp.run([_sys.executable, "-m", "pip", "install", "-q", "-U", "tabpfn"], check=False)
            import importlib, tabpfn as _tp
            importlib.reload(_tp)
            from tabpfn import TabPFNClassifier as _T
            _probe = _T(device=DEV, ignore_pretraining_limits=True); _probe.fit(FS_["full"][0][:200], y[:200]); _probe.predict_proba(FS_["full"][0][:5])
        TabPFNClassifier = _T
        CFG.update({"tabpfn_all_full": ("full", None, 0, False), "tabpfn_k6_full": ("full", 6, 0, False), "tabpfn_k4_full": ("full", 4, 0, False)})
        log("TabPFN available")
    except Exception as e:
        log("TabPFN skipped:", type(e).__name__, str(e)[:200])
        if ONLY_TABPFN:
            raise SystemExit("TabPFN unavailable in TabPFN-only run")

    def run(cfg, target, Xb, exclude=None):
        fs, K, nest, aug = CFG[cfg]
        Xa_, _ = FS_[fs]
        cand = [x for x in trs if x != exclude]
        use = cand if K is None else list(D.loc[target, cand].nsmallest(K).index)
        a = np.isin(sess, use) & (True if aug else c0)
        if cfg.startswith("tabpfn"):
            m = TabPFNClassifier(device=DEV, random_state=0, ignore_pretraining_limits=True)
        else:
            m = TabICLClassifier(n_estimators=1 if SMOKE else nest, device=DEV, random_state=0)
        m.fit(Xa_[a], y[a])
        P = np.zeros((len(Xb), 6))
        P[:, m.classes_] = m.predict_proba(Xb)
        return P

    # ============================================================ transductive self-training (teacher = blend or own model)
    PC = [f"p{i}" for i in range(6)]

    def load_teacher(name):
        if "AURA_TEACHER" in os.environ:
            fo, ft = f"{os.environ['AURA_TEACHER']}/teacher_{name}_oof.csv", f"{os.environ['AURA_TEACHER']}/teacher_{name}_test.csv"
        else:
            fo = glob.glob(f"/kaggle/input/**/teacher_{name}_oof.csv", recursive=True)[0]
            ft = glob.glob(f"/kaggle/input/**/teacher_{name}_test.csv", recursive=True)[0]
        O, Tt = pd.read_csv(fo), pd.read_csv(ft)
        pos = {(s_, int(g)): i for i, (s_, g) in enumerate(zip(O.session, O.seg))}
        Ptr = np.full((len(tr), 6), 1 / 6)
        ix = np.where(c0)[0]
        hit = [(i, pos.get((sess[i], int(tr.seg.values[i])))) for i in ix]
        miss = sum(j is None for _, j in hit)
        assert miss == 0, f"teacher misses {miss} train windows"
        OP = O[PC].values
        for i, j in hit:
            Ptr[i] = OP[j]
        tp = {a: i for i, a in enumerate(Tt.action_id)}
        Pte = Tt[PC].values[[tp[a] for a in te.action_id]]
        log("teacher", name, "loaded")
        return Ptr, Pte

    def quota(s, n):
        q = {c: 6 for c in CLASSES[1:]}
        if s == "test_3b":
            q["thumb-up"] = 1
        q["rest"] = n - sum(q.values())
        return q

    def hung_lab(P, s):
        q = quota(s, len(P))
        cols = np.array(sum([[ci] * q[c] for ci, c in enumerate(CLASSES)], []))
        r, ci = linear_sum_assignment(-np.log(P[:, cols] + 1e-6))
        o = np.empty(len(P), int); o[r] = cols[ci]
        return o

    def keep_mask(lab, conf, keep):
        """Per assigned class, keep the top `keep` fraction by teacher confidence (at least one window)."""
        m = np.zeros(len(lab), bool)
        for c in np.unique(lab):
            ix = np.where(lab == c)[0]
            k = max(1, int(np.ceil(keep * len(ix))))
            m[ix[np.argsort(-conf[ix])[:k]]] = True
        return m

    def run_st(target_fn, names):
        """target_fn(s, rows_mask, Pteacher, exclude, is_train) -> {name: probs}; LOSO over train, then test sessions."""
        oofx = {k: np.zeros((len(tr), 6)) for k in names}
        sl = np.unique(sess)[:1] if SMOKE else np.unique(sess)
        for s in sl:
            b = (sess == s) & c0
            r_ = target_fn(s, b, PT_tr[b], s, True)
            for k in names:
                oofx[k][b] = r_[k]
            log("st loso", s, {k: round(f1_score(y[b], hung_lab(r_[k], s), average="macro"), 3) for k in names})
        ev = np.isin(sess, sl) & c0
        rep = {}
        for k in names:
            pr = decode(oofx[k][ev], None, sess[ev], "hung")
            rep[k] = f1_score(y[ev], pr, average="macro"); log(k, "LOSO quota-F1", round(rep[k], 4))
        np.save(f"{OUT}/tab_oof.npy", np.stack([oofx[k][c0] for k in names]))
        tr.loc[c0, ["session", "seg", "label"]].to_csv(f"{OUT}/tab_keys.csv", index=False)
        Pt = np.zeros((len(names), len(te), 6))
        for s in sorted(te.session.unique())[:1 if SMOKE else None]:
            b = (te.session == s).values
            r_ = target_fn(s, b, PT_te[b], None, False)
            for j, k in enumerate(names):
                Pt[j, b] = r_[k]
            log("st test", s)
        np.save(f"{OUT}/tab_test.npy", Pt)
        te[["action_id", "session"]].to_csv(f"{OUT}/tab_test_meta.csv", index=False)
        json.dump(dict(cfg=names, report=rep), open(f"{OUT}/tab_report.json", "w"), indent=1)
        log("done"); raise SystemExit(0)

    if MODE in ("tabicl_tx2", "tree_st"):
        PT_tr, PT_te = load_teacher("v11")

    if MODE == "tabicl_tx2":
        # TabICL in-context transduction: target session's pseudo-labelled windows join the 10-twin context.
        # Teachers: own TabICL base vs the v11 blend; per-class confidence keep fraction 0.5 / 0.7 / 1.0.
        Xf_tr, Xf_te = FS_["full"]

        def icl(Xc, yc, Xq, nest):
            m = TabICLClassifier(n_estimators=1 if SMOKE else nest, device=DEV, random_state=0)
            m.fit(Xc, yc)
            P = np.full((len(Xq), 6), 1e-6); P[:, m.classes_] = m.predict_proba(Xq)
            return P / P.sum(1, keepdims=True)

        VAR2 = {"txo_k50c": ("own", 0.5), "txo_k70c": ("own", 0.7), "txo_k100": ("own", 1.0),
                "txt_k50c": ("t11", 0.5), "txt_k70c": ("t11", 0.7), "txt_k100": ("t11", 1.0)}

        def transduce2(s, bmask, PT, exclude, is_train):
            Xq = (Xf_tr if is_train else Xf_te)[bmask]
            cand = [x for x in trs if x != exclude]
            nb = list(D.loc[s, cand].nsmallest(10).index)
            a = np.isin(sess, nb) & c0
            P0 = icl(Xf_tr[a], y[a], Xq, 32)
            out = {"tx2_base": P0}
            folds = np.random.default_rng(0).permutation(len(Xq)) % 5
            for vn, (tn, keep) in VAR2.items():
                Pt_ = P0 if tn == "own" else PT
                lab = hung_lab(Pt_, s); conf = Pt_[np.arange(len(Pt_)), lab]
                sel = keep_mask(lab, conf, keep)
                P1 = np.zeros_like(P0)
                for f in range(5):
                    tri, tei = np.where((folds != f) & sel)[0], np.where(folds == f)[0]
                    Xc = np.vstack([Xf_tr[a]] + [Xq[tri]] * 2)
                    yc = np.concatenate([y[a]] + [lab[tri]] * 2)
                    P1[tei] = icl(Xc, yc, Xq[tei], 16)
                out[vn] = P1
            return out

        run_st(transduce2, ["tx2_base"] + list(VAR2))

    if MODE == "tree_st":
        # LightGBM (raw + session-z + tangent feats, similarity-weighted pool) + pseudo-labelled target windows (3-fold cross-fit)
        XT_tr = np.nan_to_num(np.hstack([tr[feats].values, Ztr.values, Ttr.values])).astype(np.float32)
        XT_te = np.nan_to_num(np.hstack([te[feats].values, Zte.values, Tte.values])).astype(np.float32)
        PRM = dict(PARAMS, n_estimators=10 if SMOKE else 300, learning_rate=0.05, colsample_bytree=0.3)
        WP = 3.0

        def fitp(Xa, ya, wa, Xb):
            m = lgb.LGBMClassifier(**PRM, random_state=0).fit(Xa, ya, sample_weight=wa)
            P = np.full((len(Xb), 6), 1e-6); P[:, m.classes_] = m.predict_proba(Xb)
            return P / P.sum(1, keepdims=True)

        TV = {"lst_own_k70c": ("own", 0.7, "hard"), "lst_t_k50c": ("t11", 0.5, "hard"),
              "lst_t_k70c": ("t11", 0.7, "hard"), "lst_t_soft": ("t11", 1.0, "soft")}

        def tree_st(s, bmask, PT, exclude, is_train):
            Xq = (XT_tr if is_train else XT_te)[bmask]
            a = sess != exclude
            Xa_, ya_ = XT_tr[a], y[a]
            wa_ = np.exp(-D.loc[s].reindex(sess[a]).values / 3.0) + 0.05
            P0 = fitp(Xa_, ya_, wa_, Xq)
            out = {"lst_base": P0}
            folds = np.random.default_rng(0).permutation(len(Xq)) % 3
            for vn, (tn, keep, md) in TV.items():
                Pt_ = P0 if tn == "own" else PT
                lab = hung_lab(Pt_, s); conf = Pt_[np.arange(len(Pt_)), lab]
                sel = keep_mask(lab, conf, keep)
                P1 = np.zeros_like(P0)
                for f in range(3):
                    tri, tei = np.where((folds != f) & sel)[0], np.where(folds == f)[0]
                    wq = WP * (conf[tri] if md == "soft" else np.ones(len(tri)))
                    P1[tei] = fitp(np.vstack([Xa_, Xq[tri]]), np.concatenate([ya_, lab[tri]]), np.concatenate([wa_, wq]), Xq[tei])
                out[vn] = P1
            return out

        run_st(tree_st, ["lst_base"] + list(TV))

    if MODE == "tabicl4":
        # ---- twin-metric variants, seed/K bagging and fold-wise feature selection for TabICL
        Xf_tr, Xf_te = FS_["full"]
        # session covariance signature: log-Euclidean mean covariance per band over centre windows (no re-centring)
        def sess_cov_sig(wins, sess_arr, mask):
            out = {}
            for s in np.unique(sess_arr):
                ix = np.where((sess_arr == s) & mask)[0]
                Cs = np.stack([window_covs(wins[i]["emg"]) for i in ix])
                out[s] = np.concatenate([_fn(np.mean([_fn(C, np.log) for C in Cs[:, b]], 0), lambda w: w)[IU] * WT
                                         for b in range(Cs.shape[1])])
            return out
        cs = sess_cov_sig(tr_w, sess, c0); cs.update(sess_cov_sig(te_w, te.session.values, np.ones(len(te_w), bool)))
        CS = pd.DataFrame(cs).T.loc[S.index]
        CS = (CS - CS.mean()) / (CS.std() + 1e-9)
        Dcov = pd.DataFrame(pairwise_distances(CS), index=CS.index, columns=CS.index)
        zs = lambda M: (M - M.values.mean()) / M.values.std()
        Dmix = zs(D) + zs(Dcov)
        DM = {"sig": D, "cov": Dcov, "mix": Dmix}
        V4 = {  # name: list of (metric, K, seed, topk) members averaged in log space
            "icl4_cov_k10": [("cov", 10, 0, None)],
            "icl4_mix_k10": [("mix", 10, 0, None)],
            "icl4_cov_k8": [("cov", 8, 0, None)],
            "icl4_bag3": [("sig", 8, 1, None), ("sig", 10, 2, None), ("sig", 12, 3, None)],
            "icl4_top100": [("sig", 10, 0, 100)],
        }

        def top_features(a, k):
            m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15, colsample_bytree=0.5,
                                   verbose=-1, n_jobs=-1, random_state=0).fit(Xf_tr[a], y[a])
            return np.argsort(-m.booster_.feature_importance("gain"))[:k]

        def run4(name, target, Xq, exclude):
            logs = []
            cand = [x for x in trs if x != exclude]
            for metric, K, seed, topk in V4[name]:
                nb = list(DM[metric].loc[target, cand].nsmallest(K).index)
                a = np.isin(sess, nb) & c0
                cols = top_features(np.isin(sess, cand) & c0, topk) if topk else slice(None)
                m = TabICLClassifier(n_estimators=1 if SMOKE else 32, device=DEV, random_state=seed)
                m.fit(Xf_tr[a][:, cols], y[a])
                P = np.full((len(Xq), 6), 1e-6); P[:, m.classes_] = m.predict_proba(Xq[:, cols])
                logs.append(np.log(P / P.sum(1, keepdims=True)))
            L = np.mean(logs, 0); P = np.exp(L - L.max(1, keepdims=True))
            return P / P.sum(1, keepdims=True)

        names = list(V4)
        oof4 = {k: np.zeros((len(tr), 6)) for k in names}
        sl = np.unique(sess)[:1] if SMOKE else np.unique(sess)
        for s in sl:
            b = (sess == s) & c0
            for k in names:
                oof4[k][b] = run4(k, s, Xf_tr[b], exclude=s)
            log("v4 loso", s)
        ev = np.isin(sess, sl) & c0
        rep = {}
        for k in names:
            pr = decode(oof4[k][ev], None, sess[ev], "hung")
            rep[k] = f1_score(y[ev], pr, average="macro"); log(k, "LOSO quota-F1", round(rep[k], 4))
        np.save(f"{OUT}/tab_oof.npy", np.stack([oof4[k][c0] for k in names]))
        tr.loc[c0, ["session", "seg", "label"]].to_csv(f"{OUT}/tab_keys.csv", index=False)
        Pt = np.zeros((len(names), len(te), 6))
        for s in sorted(te.session.unique())[:1 if SMOKE else None]:
            b = (te.session == s).values
            for j, k in enumerate(names):
                Pt[j, b] = run4(k, s, Xf_te[b], exclude=None)
            log("v4 test", s)
        np.save(f"{OUT}/tab_test.npy", Pt)
        te[["action_id", "session"]].to_csv(f"{OUT}/tab_test_meta.csv", index=False)
        json.dump(dict(cfg=names, report=rep), open(f"{OUT}/tab_report.json", "w"), indent=1)
        log("done"); raise SystemExit(0)

    if MODE == "tabicl_tx":
        # ---- transductive in-context adaptation: the target session's own windows (pseudo-labelled,
        # cross-fitted) are added to TabICL's context next to its 10 most similar labelled sessions.
        Xf_tr, Xf_te = FS_["full"]
        Q = lambda s, n: dict({c: 6 for c in CLASSES[1:]}, **({"thumb-up": 1} if s == "test_3b" else {}),
                              rest=n - (25 if s == "test_3b" else 30))

        def hung_lab(P, s):
            q = Q(s, len(P))
            cols = np.array(sum([[ci] * q[c] for ci, c in enumerate(CLASSES)], []))
            r, ci = linear_sum_assignment(-np.log(P[:, cols] + 1e-6))
            o = np.empty(len(P), int); o[r] = cols[ci]
            return o

        def icl(Xc, yc, Xq, nest):
            m = TabICLClassifier(n_estimators=1 if SMOKE else nest, device=DEV, random_state=0)
            m.fit(Xc, yc)
            P = np.full((len(Xq), 6), 1e-6); P[:, m.classes_] = m.predict_proba(Xq)
            return P / P.sum(1, keepdims=True)

        VAR = {"tx_dup1": (1, 1.0), "tx_dup3": (3, 1.0), "tx_conf70": (2, 0.7)}  # (repeat target rows, keep top-confidence fraction)

        def transduce(s, Xq, exclude):
            cand = [x for x in trs if x != exclude]
            nb = list(D.loc[s, cand].nsmallest(10).index)
            a = np.isin(sess, nb) & c0
            P0 = icl(Xf_tr[a], y[a], Xq, 32)
            lab = hung_lab(P0, s)
            conf = P0[np.arange(len(P0)), lab]
            out = {"tx_base": P0}
            rng = np.random.default_rng(0)
            folds = rng.permutation(len(Xq)) % 5
            for vn, (rep_, keep) in VAR.items():
                P1 = np.zeros_like(P0)
                for f in range(5):
                    tri, tei = np.where(folds != f)[0], np.where(folds == f)[0]
                    if keep < 1:
                        tri = tri[conf[tri] >= np.quantile(conf[tri], 1 - keep)]
                    Xc = np.vstack([Xf_tr[a]] + [Xq[tri]] * rep_)
                    yc = np.concatenate([y[a]] + [lab[tri]] * rep_)
                    P1[tei] = icl(Xc, yc, Xq[tei], 16)
                out[vn] = P1
            return out

        names = ["tx_base"] + list(VAR)
        oofx = {k: np.zeros((len(tr), 6)) for k in names}
        sl = np.unique(sess)[:1] if SMOKE else np.unique(sess)
        for s in sl:
            b = (sess == s) & c0
            r_ = transduce(s, Xf_tr[b], exclude=s)
            for k in names:
                oofx[k][b] = r_[k]
            log("tx loso", s)
        ev = np.isin(sess, sl) & c0
        rep = {}
        for k in names:
            pr = decode(oofx[k][ev], None, sess[ev], "hung")
            rep[k] = f1_score(y[ev], pr, average="macro"); log(k, "LOSO quota-F1", round(rep[k], 4))
        np.save(f"{OUT}/tab_oof.npy", np.stack([oofx[k][c0] for k in names]))
        tr.loc[c0, ["session", "seg", "label"]].to_csv(f"{OUT}/tab_keys.csv", index=False)
        Pt = np.zeros((len(names), len(te), 6))
        for s in sorted(te.session.unique())[:1 if SMOKE else None]:
            b = (te.session == s).values
            r_ = transduce(s, Xf_te[b], exclude=None)
            for j, k in enumerate(names):
                Pt[j, b] = r_[k]
            log("tx test", s)
        np.save(f"{OUT}/tab_test.npy", Pt)
        te[["action_id", "session"]].to_csv(f"{OUT}/tab_test_meta.csv", index=False)
        json.dump(dict(cfg=names, report=rep), open(f"{OUT}/tab_report.json", "w"), indent=1)
        log("done"); raise SystemExit(0)

    oof = {k: np.zeros((len(tr), 6)) for k in CFG}
    sess_list = np.unique(sess)[:1] if SMOKE else np.unique(sess)
    for s in sess_list:
        b = (sess == s) & c0
        for k in CFG:
            oof[k][b] = run(k, s, FS_[CFG[k][0]][0][b], exclude=s)
        log("loso", s)
    ev = np.isin(sess, sess_list) & c0
    rep = {}
    for k in CFG:
        pr = decode(oof[k][ev], None, sess[ev], "hung")
        rep[k] = f1_score(y[ev], pr, average="macro")
        log(k, "LOSO quota-F1", round(rep[k], 4))
    np.save(f"{OUT}/tab_oof.npy", np.stack([oof[k][c0] for k in CFG]))
    tr.loc[c0, ["session", "seg", "label"]].to_csv(f"{OUT}/tab_keys.csv", index=False)
    Pt = np.zeros((len(CFG), len(te), 6))
    for s in sorted(te.session.unique())[:1 if SMOKE else None]:
        b = (te.session == s).values
        for j, k in enumerate(CFG):
            Pt[j, b] = run(k, s, FS_[CFG[k][0]][1][b])
        log("test", s)
    np.save(f"{OUT}/tab_test.npy", Pt)
    te[["action_id", "session"]].to_csv(f"{OUT}/tab_test_meta.csv", index=False)
    json.dump(dict(cfg=list(CFG), report=rep), open(f"{OUT}/tab_report.json", "w"), indent=1)
    log("done")
