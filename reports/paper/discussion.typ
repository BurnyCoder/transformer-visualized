// Discussion and limitations (included from main.typ). Numbers from results/numbers.json.
#let n = json("../../results/numbers.json")
#let num(key) = if key in n { n.at(key) } else { "pending" }

*Behaviour without the textbook mechanism.* The central empirical finding is a dissociation. The trained two-layer models predict repeated sentences almost as well as the Bayes-optimal reader (H2), and a layer-1 head is causally needed (H3). Yet they mostly do not implement the previous-token → induction circuit that @elhage2021 and @olsson2022 describe for attention-only models, and that our hand-crafted model implements exactly (H1, H4, H5 falsified).

We see three candidate explanations, none of which we have established:
- *MLPs and long paths.* Ablations and term importance show that much of the copying runs through MLP0 → layer-1 head → MLP1 paths. The MLPs could re-encode token identity in a form the layer-1 heads match on, and the K-composition with a single layer-0 head that our preregistered test measures would then be redundant.
- *Distributed or partial previous-token information.* Several layer-0 heads attend partly to the previous token and to sentence-initial determiners. The information a layer-1 key needs could be spread across both layer-0 heads.
- *Calibration rather than target selection.* The trained models beat the one-word induction oracle, but in this grammar one-word and whole-prefix matching pick nearly the same targets. Their advantage therefore most likely comes from knowing how confident to be (the Bayes copy belief grows with the matched prefix length). That requires information about several preceding words.

The exploratory query/key input cuts (Appendix C, @tab:cuts) favour a combination of the first two explanations. Removing both layer-0 heads' direct writes from a layer-1 head's keys barely changes its induction attention. Removing them *together with MLP0's output* removes most of it in every seed, while the same cut on the query side has smaller effects. This is what one would expect if the previous-word information collected by layer-0 attention reaches the layer-1 keys mainly through MLP0, a K-composition routed through an MLP, which the preregistered direct-path test (a single head's write into the keys) and the direct composition scores cannot see. The cut also removes MLP0's other features, so this is a hypothesis supported by an exploratory ablation, not an established mechanism. Path patching (layer-0 attention → MLP0 → layer-1 keys) is the confirming test.

*Baselines and controls.*
- *No-repeat control (H7, supported).* Models trained without repeated sentences realise no in-context gain ($G =$ #num("ctrl_norep_G")). The main models' gain is learned in-context copying, not recall of memorised sentences.
- *Two layers (H6a, falsified).* The preregistered expectation, based on @olsson2022 and @sanford2024, was clearly wrong for this task: a 1-layer model reaches $G =$ #num("base_1layer_G"). The one-layer lower bound for induction is asymptotic. In a rigid grammar with about three sentences per context, one-layer skip-trigram copying (attend to an earlier word of the class that comes next, and copy it) recovers most of the gain. A recent study of a trigger-copy task likewise finds one-layer shortcuts when the data allow them (Kawata et al. 2025, arXiv 2512.18634).
- *Attention needed (H6b, inconclusive).* The MLP-only model reaches $G =$ #num("base_mlponly_G"), just above the preregistered bound of 0.05. A predictor that knows only (current word, position), estimated by counting, reaches the same value ($G =$ #num("posbigram_G")). Position carries a little information because copies repeat the lengths of earlier sentences. The preregistered bound wrongly assumed a position-blind ceiling of 0.

*Is the absence of the textbook circuit an artefact?* Several features of our setup differ from those in which the textbook circuit reliably forms:
- positions enter the residual stream (Olsson et al. and ARENA keep them out; with positions in the stream, Olsson et al. describe an alternative pointer-arithmetic route);
- a short context;
- a grammar that offers shortcuts;
- narrow heads ($d_"head" = 8$).

Before running further experiments we registered a control (preregistration addendum 1, git tag `prereg-addendum-1`). It trains our architecture and the canonical attention-only + shortformer architecture on repeated random spans without grammar, in a 2×2 design with the grammar runs, plus a wide-head variant. Its results are in Appendix F.

*What this means for explanations.* A visualization of a trained network is only as truthful as the analysis behind it. Had we drawn the textbook story onto the trained model, the page would have been wrong for four of five seeds. Our tool therefore shows the textbook circuit on the hand-crafted model, where it is true by construction, and invites the viewer to compare it with the trained model. Every view is computed from the actual weights, so the comparison is honest.

*Copying is gated by grammar.* Neither the trained nor the hand-crafted models copy ungrammatical continuations reliably (OOD probes, §7.5). Training covered all 4,960 sentences, so a skeptic could argue the trained models recall memorised sentences instead of copying from context. They do copy from context: G is computed only on positions where the sentence is a copy, and the no-repeat control shows no in-context gain. But what they copy is restricted to grammatical continuations.

*Limitations.*
1. One toy grammar, one architecture family, one optimiser. Effects of scale are tested only through d_model 16/64 sensitivity runs.
2. At d_model = 32, composition scores are weak evidence: the random baseline is ≈ $1\/sqrt(32)$.
3. The H3 rule ablates one val-selected head; when two heads share the work it can underestimate layer 1's importance.
4. The pilot's chosen learning rate lies at the grid edge.
5. The frozen-gate path expansion is exact for a single input but describes the network's computation only locally.
6. Nothing here measures whether the visualization helps people learn. A controlled user study, such as those of @cho2024, is future work.
7. Claude Code wrote the code and text. They are checked by tests, fact-checked against sources, and released together with all results so they can be audited.
