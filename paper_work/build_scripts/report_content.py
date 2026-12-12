# -*- coding: utf-8 -*-
"""Content spec for the GenEvac-Sentinel integrated report.

Block types: h1 h2 h3 p bullets table img code callout pagebreak
Inline markup: **bold**  `code`
Evidence tags used throughout: [VERIFIED] [REPORTED] [ASSUMED]
"""
R = "/Users/apple/Documents/5th sem el/main_el_5/genevac-final/"
FIG = R + "results/model_benchmark/figures/"
PA = R + "presentation_assets/"

TITLE = "GenEvac-Sentinel"
SUBTITLE = "Integrated Crowd Evacuation Simulation with Vision-Based Population Estimation"
TAGLINE = "Final Technical Report: Module A (Video Population Estimation) and Module B (Simulation, Prediction and Safety Analytics)"
META = [
    "Project: GenEvac-Sentinel, 5th semester engineering project",
    "Version 1.0, draft for review, 11 December 2026",
    "Prepared by: GenEvac project team (Module A and Module B)",
]

CONTENTS = [
    "1. Introduction and Motivation",
    "2. System Overview and End-to-End Workflow",
    "3. Module A: Vision-Based Population Estimation",
    "4. Module B Part 1: Simulation Engine and Layout Families",
    "5. Module B Part 2: Analytics and Prediction Architecture",
    "6. Trajectory Prediction Benchmark",
    "7. Safety Layer, ERSI, and Layout Comparison",
    "8. The Integrated Visual Application",
    "9. Upload-to-Simulation Web Front End (Design)",
    "10. Verification and Testing",
    "11. Limitations and Threats to Validity",
    "12. Conclusion and Future Work",
    "Appendices A to C: Reproduction commands, artifact reference, glossary",
]

B = []  # blocks
def add(*blk): B.append(blk)

# ---------------------------------------------------------------- Abstract
add("h1", "Abstract")
add("p", "GenEvac-Sentinel is an evacuation simulation and safety analytics platform. Its goal is to take a "
    "video of a real space, estimate how many people are present, place that population into a chosen building "
    "layout, and then simulate, predict and score the resulting evacuation. The system is split into two modules. "
    "**Module A** studies computer-vision signals for crowd analysis: person detection (YOLOv8n fine-tuned on "
    "CrowdHuman), crowd-density regression, optical flow, temporal models and a four-level crowd-risk taxonomy. "
    "**Module B** contains the simulation engine (Part 1) and the analytics, trajectory-prediction and verification "
    "stack (Part 2), including an evacuation-specific diffusion predictor (Evacuation MID), a collision-avoidance safety "
    "layer, a provisional Evacuation Route Safety Index (ERSI) and a layout comparison framework.")
add("p", "This report documents the full system. It describes the Module A methods and their measured results, the "
    "Module B architecture and its benchmark results on the ETH/UCY pedestrian datasets and on four procedural "
    "building layouts, and the integrated interactive application. It also specifies the planned bridge between the "
    "two modules: a web page where a user uploads a video, the YOLO detector produces a per-frame person count, "
    "the mean of those counts becomes the simulation population, and the user then selects a layout and runs "
    "the simulation.")
add("p", "**How to read the evidence in this report.** Every claim carries one of three tags. "
    "**[VERIFIED]** means the number was produced by code in this repository and is traceable to a result file. "
    "**[REPORTED]** means the number is taken from the Module A technical report and was not re-run for this document. "
    "**[ASSUMED]** means it is a design decision or an illustrative example that has not been implemented or measured. "
    "No measured result in this report has been invented; assumptions are labelled as such wherever they appear.")
add("callout", "KEY RESULTS AT A GLANCE",
    ["[VERIFIED] On ETH/UCY (2,350 windows, 5 scenes) a constant-velocity baseline is the most accurate non-oracle "
     "predictor on 4 of 5 scenes; Evacuation MID is the best learned predictor and the best stochastic one.",
     "[VERIFIED] The safety layer removed all wall violations in the tested runs (96 to 0 wall-violating trajectories across N = 4, 8, 16).",
     "[VERIFIED] Across four layouts with 12 pedestrians, a single 1.2 m bottleneck raised mean clearance time by 78% and lowered provisional ERSI by 12 points relative to an open hall.",
     "[REPORTED] The fine-tuned YOLOv8n reaches mAP@0.50 = 0.830 on CrowdHuman validation and MAE = 1.32 persons per frame on sparse PETS-2009 video, with a positive counting bias of +1.29.",
     "[ASSUMED] Population = rounded mean of per-frame YOLO counts over the uploaded clip."])

add("h2", "Contents")
add("bullets", CONTENTS)

# ------------------------------------------------------------ 1 Introduction
add("h1", "1. Introduction and Motivation")
add("p", "Crowd emergencies are rare but severe. Building designers and safety officers need ways to ask "
    "'what would happen here with this many people?' before an incident. Two things make that hard. First, the "
    "number of people is usually an estimate, not a known quantity. Second, the geometry of the space (exits, "
    "bottlenecks, pillars, rooms) changes outcomes dramatically, and these effects are hard to reason about by hand.")
add("p", "GenEvac-Sentinel addresses both. It connects a perception stage, which turns an ordinary video into a "
    "population estimate, to a simulation and analytics stage, which turns that population and a chosen layout into "
    "measurable evacuation outcomes: clearance time, throughput, congestion, collisions, predicted trajectories and a "
    "route-safety score.")
add("h2", "1.1 Objectives")
add("bullets", [
    "Estimate the number of people in an uploaded video using a fine-tuned person detector (Module A).",
    "Simulate evacuation of that population in selectable building layouts using a physics-based engine (Module B Part 1).",
    "Predict future pedestrian trajectories with a diffusion-based model and verify them with a safety layer (Module B Part 2).",
    "Quantify and compare layouts with transparent, direction-aware metrics (clearance time, throughput, ERSI, Delta Score).",
    "Provide an interactive visual application for inspection and presentation of all of the above.",
])
add("h2", "1.2 Module Ownership and Scope")
add("table", ["Component", "Responsibility", "Status in this report"], [
    ["Module A", "Vision research: detection, density, optical flow, temporal models, risk taxonomy", "Results summarised from the Module A technical report [REPORTED]; integration bridge is a design [ASSUMED]"],
    ["Module B Part 1", "Authoritative simulation engine and procedural layout generation", "Used as a read-only dependency; layouts and runs [VERIFIED]"],
    ["Module B Part 2", "Observation adapter, metrics, heatmaps, prediction, safety, comparison, export, application", "Implemented and benchmarked [VERIFIED]"],
], [0.18, 0.46, 0.36], "Table 1. Module ownership and evidence status.")

# ---------------------------------------------------------------- 2 Overview
add("h1", "2. System Overview and End-to-End Workflow")
add("p", "The intended end-to-end workflow has four stages. Stages 2 to 4 are implemented today; stage 1 exists as "
    "separate Module A research code, and the bridge between stage 1 and stage 2 is specified in Section 9.")
add("table", ["Stage", "Description", "Component", "Status"], [
    ["1. Perceive", "User uploads a video; YOLOv8n counts people in sampled frames; the mean count becomes the population N", "Module A detector + web page", "Detector [REPORTED]; web bridge [ASSUMED]"],
    ["2. Configure", "User selects a layout family (open hall, bottleneck, corridor network, multi-room) and optional parameters", "Layout generator / selector", "[VERIFIED]"],
    ["3. Simulate", "Physics engine moves N pedestrians to exits; MID predicts trajectories; safety layer checks them", "Module B Part 1 and 2", "[VERIFIED]"],
    ["4. Analyse", "Metrics, heatmaps, ERSI, layout deltas and exports are produced and shown live", "Module B Part 2", "[VERIFIED]"],
], [0.13, 0.43, 0.24, 0.20], "Table 2. End-to-end workflow.")
add("h2", "2.1 Architecture")
add("code", "  Uploaded video\n"
            "       |\n"
            "       v\n"
            "  [Module A] YOLOv8n person detector --> per-frame counts --> mean --> population N   (design [ASSUMED])\n"
            "       |\n"
            "       v\n"
            "  Layout selection  (open_hall | bottleneck | corridor_network | multi_room)\n"
            "       |\n"
            "       v\n"
            "  [Module B Part 1] SimulationEngine  (read-only, authoritative physics)\n"
            "       |  non-invasive polling\n"
            "       v\n"
            "  [Module B Part 2] SimulationTrajectoryAdapter --> TrajectoryHistoryBuffer\n"
            "       |--> Metrics / Heatmaps / Live analytics\n"
            "       |--> ConstantVelocity, Social-LSTM, Evacuation MID --> Safety layer\n"
            "       |--> ERSI, Delta Score, Scenario comparison\n"
            "       v\n"
            "  Integrated visual application + CSV/JSON/Markdown exports")
add("p", "A key design rule is that Module B Part 2 never mutates the simulation. The adapter only reads engine "
    "snapshots at a fixed cadence (0.4 s), deduplicates them, and stores them in run-scoped immutable buffers. "
    "Tests confirm that engine state is identical before and after ingestion.")

# ---------------------------------------------------------------- 3 Module A
add("h1", "3. Module A: Vision-Based Population Estimation")
add("p", "Module A was developed as a set of modular research pipelines rather than a single deployed model. This section "
    "summarises the components relevant to this project. All numbers in Sections 3.1 to 3.4 are [REPORTED] from the "
    "Module A technical report and were not re-run here.")
add("h2", "3.1 Datasets")
add("table", ["Dataset", "Role", "Size"], [
    ["CrowdHuman", "Fine-tune YOLOv8n for dense pedestrian detection", "15,000 train images (339,565 boxes); 4,370 val images (99,481 boxes)"],
    ["ShanghaiTech A/B", "Train crowd-density regressor", "1,195 cleaned images, 328,823 head annotations"],
    ["UMN Crowd Activity", "Optical flow, temporal modelling, annotation", "7,739 frames, 30 FPS, 11 scenarios, 3 camera views"],
    ["PETS-2009 S2.L1", "Independent counting validation", "795 frames, 4,650 ground-truth boxes (mean 5.85 persons per frame)"],
    ["HERMES bottleneck", "Physical trajectory features, annotation", "5 bottleneck widths (2.4 to 5.0 m), 348 to 352 tracked pedestrians per run"],
], [0.22, 0.36, 0.42], "Table 3. Module A datasets [REPORTED].")
add("h2", "3.2 Person Detection with YOLOv8n (used for population)")
add("p", "Person detection uses Ultralytics YOLOv8n fine-tuned from the pretrained COCO checkpoint on CrowdHuman "
    "(class 0, ignoring regions marked ignore). Inference uses confidence threshold 0.25 and image size 640. "
    "Fine-tuning improved every validation metric over the pretrained baseline.")
add("table", ["Evaluation target", "Model", "Precision", "Recall", "mAP@0.50", "mAP@0.50:0.95"], [
    ["CrowdHuman val (4,370 images)", "Pretrained yolov8n.pt", "0.655", "0.446", "0.511", "0.251"],
    ["CrowdHuman val (4,370 images)", "Fine-tuned", "0.855", "0.718", "0.830", "0.514"],
], [0.28, 0.2, 0.12, 0.1, 0.13, 0.17], "Table 4. Detection quality on CrowdHuman validation [REPORTED].")
add("p", "On independent sparse-crowd video (PETS-2009 S2.L1, 795 frames) the fine-tuned detector achieved a count "
    "**MAE of 1.318**, **RMSE of 1.696** and a **mean signed error of +1.291**, meaning it tends to overcount slightly. "
    "Observed failure modes were recall saturation in heavily occluded scenes and duplicate or false detections on "
    "low-resolution pedestrians.")
add("h2", "3.3 Crowd-Density Estimation (not used for population)")
add("p", "CrowdDensityNet is a compact CSRNet-style dilated CNN (879,393 parameters). It reached an overall test "
    "MAE of 58.9 on ShanghaiTech (Part A 122.1, Part B 22.5). Under transfer to sparse PETS-2009 video it overcounted "
    "systematically (mean prediction 13.9 against a true mean of 5.85, MAE 8.07). Because population estimates for "
    "typical uploaded clips are expected to be sparse to moderate, **this project uses the YOLO detector, not the density model**. "
    "The density model remains a candidate fallback for very dense footage.")
add("table", ["Method", "Dataset", "MAE", "Mean signed error", "Suitable here?"], [
    ["YOLOv8n (fine-tuned)", "PETS-2009 (sparse)", "1.318", "+1.291", "Yes, primary"],
    ["CrowdDensityNet", "PETS-2009 (sparse)", "8.068", "+8.068", "No (large overcount)"],
    ["CrowdDensityNet", "ShanghaiTech (dense)", "58.92", "+8.78", "Possible dense fallback"],
], [0.26, 0.24, 0.1, 0.2, 0.2], "Table 5. Counting methods compared [REPORTED].")
add("h2", "3.4 Motion, Temporal and Risk Components")
add("bullets", [
    "**Optical flow (Farneback):** six interpretable motion metrics over 134 two-second UMN intervals; "
    "directional consistency became unstable when fewer than 0.10% of pixels moved (16 of 134 intervals).",
    "**Temporal models:** adding optical-flow features improved leave-one-scenario-out accuracy from 0.774 to 0.896, "
    "but both models failed to generalise across unseen camera venues (accuracy 0.32 to 0.37).",
    "**Four-level risk taxonomy:** Normal, Moderate, Dense, Risky (plus Unassessable and Abstained). A single-annotator pilot "
    "produced 195 zone-window annotations (Normal 71, Moderate 56, Dense 54, Risky 14 across 137 windows).",
])
add("p", "These components inform future risk-aware extensions, but they are not part of the population pipeline described next.")
add("h2", "3.5 Population Estimation Procedure (Design)")
add("callout", "[ASSUMED] DESIGN DECISION",
    ["The simulation population is the arithmetic **mean of per-frame YOLO person counts** over the uploaded video, rounded to the nearest integer."])
add("p", "The procedure is:")
add("bullets", [
    "Decode the video and sample frames at a fixed rate (assumed 2 frames per second, capped at a maximum number of frames).",
    "Run the fine-tuned YOLOv8n detector on each sampled frame with confidence 0.25 and image size 640; count detections of class person.",
    "Compute the mean of the per-frame counts and round to the nearest integer to obtain N.",
    "Clamp N to the supported simulation range (Section 9.3) and show the per-frame count series to the user for confirmation.",
])
add("h3", "Why the mean, and what it implies")
add("p", "Averaging suppresses random per-frame noise such as a person briefly missed or doubly detected. It does not remove "
    "systematic bias. From the PETS-2009 measurement above, the detector overcounts by about 1.29 people per frame on a "
    "scene averaging 5.85 people, so a sparse clip can be overestimated by roughly 22% [REPORTED bias applied as an estimate]. "
    "The mean also under-represents the crowd if the clip includes long empty stretches or if people enter and leave. "
    "For clips showing a stable crowd the mean is appropriate. The per-frame series is therefore shown to the user "
    "so that the estimate can be adjusted before simulation.")
add("callout", "ILLUSTRATIVE EXAMPLE (hypothetical numbers, not a measurement)",
    ["Suppose a 60 s clip is sampled at 2 frames per second, giving 120 frames. If the per-frame detector counts have a mean of 37.6, "
     "the estimated population is N = 38. This example only demonstrates the arithmetic; it does not come from a real video."])
add("h2", "3.6 Module A Limitations")
add("bullets", [
    "Detector hyperparameters (epochs, learning rate, batch size) were not all recorded in the repository artifacts.",
    "Counting accuracy was validated only on sparse footage; dense-video ground truth was not available.",
    "Image-space measurements are not calibrated to physical units outside the HERMES floor coordinates.",
    "Venue generalisation of the temporal models failed, and the risk annotation is single-annotator.",
])

# ---------------------------------------------------------------- 4 Module B Part 1
add("h1", "4. Module B Part 1: Simulation Engine and Layout Families")
add("p", "The simulation engine is the authoritative physics and agent-movement loop. It is treated as a read-only "
    "dependency by all analytics code. Pedestrians are agents with position, velocity, radius, status "
    "(active, evacuated, blocked) and a target exit. A Social Force evacuation baseline is also provided and is used "
    "for the layout and population scaling experiments.")
add("h2", "4.1 Procedural Layout Families")
add("table", ["Layout", "Size (m)", "Exits", "Distinguishing feature"], [
    ["open_hall", "40 x 30", "2", "Large open space with 6 pillar obstacles (baseline)"],
    ["bottleneck", "40 x 20", "1", "Single exit with a 1.2 m constriction"],
    ["corridor_network", "40 x 23", "3", "T-junction corridor network"],
    ["multi_room", "30 x 27", "2", "Four rooms joined by a main corridor"],
], [0.22, 0.14, 0.1, 0.54], "Table 6. Procedural layout families [VERIFIED].")
add("p", "Layouts are generated deterministically from a geometry seed and family parameters, for example the number of rooms. "
    "Each layout is validated before use, and previews can be inspected in the graphical selector.")
add("img", PA + "mode1_original_simulation.png", 0.8, "Figure 1. Original simulation mode: pedestrians, obstacles, exits and telemetry panel.")

# ---------------------------------------------------------------- 5 Module B Part 2
add("h1", "5. Module B Part 2: Analytics and Prediction Architecture")
add("p", "Module B Part 2 was delivered in ten phases. Each phase has automated tests, and the delivery document reports "
    "247 passing tests across the full suite at the time of the freeze [REPORTED from the delivery document].")
add("table", ["Phase", "Subsystem", "Scope"], [
    ["1", "Core architecture", "Data models, contract validation"],
    ["2", "Core metrics", "Clearance time, minimum separation, density, speed"],
    ["3", "Observation adapter", "Non-invasive polling, cadence filtering, run isolation"],
    ["4", "Spatial heatmaps", "Occupancy, physical density (persons per m2), dwell time"],
    ["5", "Live analytics", "Pipeline with deduplicated, bounded chart series"],
    ["6", "Scenario comparison", "Formal definitions, comparability gate, baseline deltas"],
    ["7", "Prediction", "Constant-velocity baseline and Evacuation MID"],
    ["8", "Export", "CSV inventories, JSON schema, Markdown reports"],
    ["9", "Verification", "Integration pipeline and boundary edge cases"],
    ["10", "Experiments", "Scenario studies, prediction benchmark, heatmap profiling"],
], [0.1, 0.25, 0.65], "Table 7. Module B Part 2 phases.")
add("h2", "5.1 Observation and History")
add("p", "The adapter polls engine snapshots at a 0.4 s cadence, validates and deduplicates observations, and stores them in a "
    "run-scoped trajectory history buffer that produces immutable snapshots for the predictors. Evaluation samples enforce "
    "leak-free windows: history timestamps are at or before the reference time and ground truth is strictly after it.")
add("h2", "5.2 Metrics, Heatmaps and Comparison")
add("bullets", [
    "**Metrics:** clearance time, mean evacuation time, throughput, minimum pedestrian separation, density and speed.",
    "**Heatmaps:** occupancy, physical density and dwell-time grids with normalisation.",
    "**Comparison:** a comparability gate checks that controlled factors match before reporting baseline deltas. Metrics that cannot be compared are reported as NOT_COMPARABLE rather than coerced.",
    "**Honest status values:** missing data is reported as UNAVAILABLE or INSUFFICIENT_DATA, never as zero.",
])

# ---------------------------------------------------------------- 6 Prediction benchmark
add("h1", "6. Trajectory Prediction Benchmark")
add("h2", "6.1 Models")
add("table", ["Model", "Type", "Samples K", "Parameters", "Checkpoint"], [
    ["ConstantVelocityPredictor", "Kinematic baseline", "1", "0", "none"],
    ["SocialLSTMPredictor", "Deterministic LSTM", "1", "91,554", "1.09 MB"],
    ["EvacuationMIDPredictor", "Evacuation diffusion, stochastic", "20", "159,320", "634 KB"],
    ["MIDPredictor", "General MID-inspired diffusion", "20", "1,600,898", "18.9 MB"],
], [0.30, 0.28, 0.1, 0.16, 0.16], "Table 8. Evaluated predictors [VERIFIED].")
add("p", "Evacuation MID conditions each sample on pedestrian history, neighbour interaction features (closest point of approach, "
    "time to collision, front cone, local density), the target exit and obstacle geometry. Each sample is guided independently "
    "so that diverse alternatives, for example passing an obstacle on its left or right, remain separate rather than averaged.")
add("h2", "6.2 Protocol")
add("bullets", [
    "ETH/UCY leave-one-scene-out held-out scenes: ETH, HOTEL, ZARA1, ZARA2, UNIV.",
    "8 observed steps and 12 predicted steps at 0.4 s; non-overlapping windows (stride 20); 2,350 windows in total (51 + 145 + 183 + 379 + 1,592).",
    "K = 20 samples for stochastic models, seed 42. All four models were verified to evaluate the identical sample IDs (100% match, 0 failures).",
    "Ordinary accuracy (deterministic or mean trajectory) is reported separately from oracle best-of-K error, which is optimistic by construction.",
    "Trajectron++ and a layout-conditioned MID variant were NOT EVALUATED (missing external repository or trained checkpoint). The Stanford Drone Dataset was NOT EVALUATED (missing homographies).",
])
add("h2", "6.3 Accuracy")
add("table", ["Scene (windows)", "Const. velocity", "Social-LSTM", "Evac. MID (mean traj.)", "MIDPredictor (mean traj.)"], [
    ["ETH (51)", "1.0161", "**1.0049**", "1.0283", "1.7945"],
    ["HOTEL (145)", "**0.4424**", "0.9263", "0.4740", "1.1351"],
    ["ZARA1 (183)", "**0.4511**", "0.4837", "0.4612", "0.8663"],
    ["ZARA2 (379)", "**0.3939**", "0.4436", "0.4209", "1.4722"],
    ["UNIV (1,592)", "**0.5624**", "0.6661", "0.5802", "1.0941"],
], [0.22, 0.17, 0.17, 0.22, 0.22], "Table 9. Non-oracle ADE in metres (lower is better, best in bold) [VERIFIED].")
add("table", ["Scene", "Evac. MID best-of-20 ADE", "MIDPredictor best-of-20 ADE", "Evac. MID diversity (m)", "MIDPredictor diversity (m)"], [
    ["ETH", "0.7804", "0.9284", "0.352", "1.483"],
    ["HOTEL", "0.3094", "0.7086", "0.350", "1.199"],
    ["ZARA1", "0.2904", "0.4560", "0.359", "1.137"],
    ["ZARA2", "0.2868", "0.6263", "0.352", "1.280"],
    ["UNIV", "0.3857", "0.9559", "0.351", "1.623"],
], [0.12, 0.22, 0.24, 0.21, 0.21], "Table 10. Oracle best-of-K ADE and sample diversity [VERIFIED]. Oracle error is not a deployable accuracy.")
add("img", FIG + "fig1_eth_ucy_non_oracle_accuracy.png", 0.95, "Figure 2. Non-oracle ADE across the five ETH/UCY scenes.")
add("img", FIG + "fig2_stochastic_non_oracle_vs_oracle.png", 0.95, "Figure 3. Stochastic models: non-oracle versus oracle best-of-K error.")
add("p", "**Findings.** The constant-velocity baseline is hard to beat on ordinary accuracy because most pedestrian motion in these "
    "scenes is nearly straight. Social-LSTM leads narrowly on ETH only. Evacuation MID is the closest learned model to the baseline, "
    "gives the best stochastic results, and is the only model that natively integrates with the simulator. "
    "We therefore do **not** claim that MID is more accurate than constant velocity; its value is multi-modal alternatives "
    "and obstacle-aware sampling.")
add("h2", "6.4 Computational Cost")
add("table", ["Model", "ETH ms", "HOTEL ms", "ZARA1 ms", "ZARA2 ms", "UNIV ms"], [
    ["ConstantVelocity", "0.01", "0.02", "0.03", "0.02", "0.02"],
    ["Social-LSTM", "3.70", "4.52", "8.19", "5.92", "4.17"],
    ["Evacuation MID (K = 20)", "21.89", "28.63", "25.24", "39.80", "24.06"],
    ["MIDPredictor (K = 20)", "127.07", "191.84", "172.44", "129.01", "128.08"],
], [0.28, 0.14, 0.15, 0.15, 0.14, 0.14], "Table 11. Mean CPU latency per sample, batch size 1, 2 warm-up calls excluded [VERIFIED]. Not hardware-independent.")
add("img", FIG + "fig3_latency_and_pareto.png", 0.95, "Figure 4. Latency and accuracy-latency trade-off.")
add("p", "Engine-only scaling on the main building measured 14.3 ms per physics step at N = 10, 36.4 ms at N = 25 and 69.4 ms at N = 50 "
    "[VERIFIED]. Population sizes above 50 were not profiled, which matters for the upload workflow (Section 9.3).")
add("img", FIG + "fig3c_engine_scalability.png", 0.85, "Figure 5. Simulation engine scalability with population.")

# ---------------------------------------------------------------- 7 Safety, ERSI, layouts
add("h1", "7. Safety Layer, ERSI, and Layout Comparison")
add("h2", "7.1 Collision-Avoidance Safety Layer")
add("p", "The safety layer post-processes predicted trajectories. It projects points that would leave the walkable area or cross "
    "obstacles back to feasible positions, and it reports how many trajectories were infeasible and how far points moved. "
    "It is read-only with respect to the simulation. Results are simulator-relative and must not be read as real-world accuracy.")
add("table", ["Population", "Trajectories", "Wall violations (raw to corrected)", "Neighbour-risk (raw to corrected)", "Mean displacement (m)"], [
    ["4", "40", "16 to 0", "0 to 0", "0.042"],
    ["8", "80", "36 to 0", "47 to 0", "0.209"],
    ["16", "160", "44 to 0", "56 to 3", "0.155"],
], [0.14, 0.16, 0.26, 0.24, 0.2], "Table 12. Safety layer on the main building with Evacuation MID [VERIFIED].")
add("p", "Wall violations fell to zero in every tested population, at a cost of roughly 51 to 105 ms per agent. Some residual pairwise "
    "conflicts remain at higher populations, so the layer reduces rather than eliminates interaction risk.")
add("img", FIG + "fig4_safety_layer_comparison.png", 0.9, "Figure 6. Safety layer effect on violations and risk.")
add("h2", "7.2 Provisional Evacuation Route Safety Index (ERSI)")
add("p", "For a structurally feasible route, ERSI combines five normalised risk components r_i in [0, 1] using a weighted geometric product:")
add("code", "ERSI = 100 * product over i=1..5 of (1 - r_i)^(w_i)        (0 to 100, higher is safer)\n"
            "r_L   detour       = clip((L / Lmin - 1) / 0.5, 0, 1)\n"
            "r_C   clearance    = clip(1 - Cmin / 1.0 m, 0, 1)\n"
            "r_rho peak density = clip(rho_max / 4.0 persons per m2, 0, 1)\n"
            "r_Q   exit queue   = clip(Q / 20 pedestrians, 0, 1)\n"
            "r_V   visibility   = clip(1 - V / 10 m, 0, 1)")
add("callout", "PROVISIONAL STATUS",
    ["ERSI weights are equal (0.2 each) and thresholds are engineering defaults. The index is not empirically calibrated, smoke physics is not simulated, "
     "and infeasible routes return INFEASIBLE rather than a number. ERSI is a comparative indicator, not a validated safety rating."])
add("h2", "7.3 Delta Score")
add("p", "For a baseline value M_base and candidate value M_cand the Delta Score reports the raw difference in original units, a direction-aware "
    "improvement (positive means better, accounting for whether higher or lower is better), and the relative percentage change. "
    "A formal ERSI delta is computed only when both results are feasible and share identical formula version, weights, thresholds and "
    "measurement protocol; otherwise the result is NOT_COMPARABLE.")
add("h2", "7.4 Four-Layout Comparison")
add("p", "All four layout families were run with the Social Force evacuation baseline, N = 12 pedestrians and seeds 42, 43 and 44 "
    "(12 runs, all completing evacuation).")
add("table", ["Layout", "Clearance (s)", "Mean evac. time (s)", "Throughput (ped/s)", "Wall/obst. violations", "ERSI"], [
    ["open_hall (baseline)", "16.27 +/- 0.57", "9.77 +/- 1.66", "0.738 +/- 0.026", "2.00", "96.30 +/- 1.20"],
    ["bottleneck", "29.00 +/- 0.79", "18.77 +/- 0.56", "0.414 +/- 0.012", "5.67", "84.29 +/- 0.53"],
    ["corridor_network", "**13.30 +/- 1.45**", "**7.97 +/- 1.69**", "**0.909 +/- 0.099**", "**0.00**", "96.08 +/- 0.81"],
    ["multi_room", "15.57 +/- 1.24", "11.76 +/- 0.13", "0.774 +/- 0.059", "51.33", "93.65 +/- 0.17"],
], [0.2, 0.16, 0.17, 0.17, 0.15, 0.15], "Table 13. Layout comparison, N = 12, three seeds [VERIFIED].")
add("table", ["Layout vs open_hall", "Clearance time", "Throughput", "Mean evac. time", "ERSI (3-seed mean)"], [
    ["bottleneck", "+78.3% (worse)", "-43.9% (worse)", "+92.1% (worse)", "-12.5% (worse)"],
    ["corridor_network", "-18.2% (better)", "+23.2% (better)", "-18.5% (better)", "-0.2% (about equal)"],
    ["multi_room", "-4.3% (better)", "+4.8% (better)", "+20.3% (worse)", "-2.7% (worse)"],
], [0.22, 0.2, 0.19, 0.19, 0.2], "Table 14. Delta Score relative to open_hall [VERIFIED].")
add("p", "**Interpretation.** The 1.2 m bottleneck is by far the weakest layout: clearance takes 78% longer and ERSI drops by about 12 points, "
    "driven by the geometric clearance risk. The corridor network evacuates fastest with no wall or collision events. "
    "The multi-room layout has high wall and obstacle violation counts for the simulated agents even though its clearance is competitive, "
    "which suggests that its door and room geometry needs attention. This is a simulator comparison and does not predict real buildings.")
add("img", FIG + "fig6_sfm_and_ersi_robustness.png", 0.95, "Figure 7. Population scaling of collisions, clearance time and ERSI (six seeds).")
add("callout", "A DISCLOSED GAP",
    ["The corridor_network layout was NOT EVALUATED for MID plus safety: the MID adapter assumes a solid rectangular bounding box and rejects the "
     "non-rectangular T-junction. It runs correctly on the simulation engine and the Social Force baseline. This is an adapter limitation, not a model result."])

# ---------------------------------------------------------------- 8 Application
add("h1", "8. The Integrated Visual Application")
add("p", "The interactive application renders the simulation in a window with a telemetry panel, prediction provenance, safety status and a legend. "
    "It supports four operating modes: **original** (unmodified physics baseline), **prediction** (MID candidate paths shown, behaviour unchanged), "
    "**assisted** (safety-checked MID routes adopted when accepted) and **driven** (MID drives routes).")
add("img", PA + "mode2_mid_prediction_only.png", 0.9, "Figure 8. Prediction mode: K candidate paths for the selected pedestrian with provenance and safety status.")
add("img", PA + "mode3_mid_assisted_evacuation.png", 0.9, "Figure 9. Assisted evacuation mode with adopted routes.")
add("h2", "8.1 Multi-Pedestrian Overlays")
add("p", "By design, the heavy prediction layers (K candidate paths, selected candidate, adopted route, safety and social overlays) are drawn for one selected "
    "pedestrian, because computing and drawing them for everyone would be slow and unreadable. The application was extended so that three additional pedestrians "
    "also show a movement trail and heading arrow, and, when MID predictions are on, their own K candidate paths in their own colour. "
    "This makes branching around obstacles visible for several agents at once. The extension reuses already recorded paths and caches predictions per step, "
    "and the existing 62 visualisation tests continue to pass [VERIFIED]. The count of extra pedestrians is a single constant.")
add("h2", "8.2 Launching from the Terminal")
add("p", "Layout, population and mode are chosen with command-line options, without the graphical selector:")
add("code", "PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app \\\n"
            "    --layout bottleneck --population 40 --mode prediction")
add("p", "Further options include `--layout-param` for family parameters, `--map` for a saved layout, `--seed` and `--geometry-seed` for reproducibility, "
    "`--launcher` for the graphical selector and `--presentation` for the five-stage presentation mode. This is the exact call that the web bridge "
    "described next will make once a population has been estimated.")

# ---------------------------------------------------------------- 9 Web front end
add("h1", "9. Upload-to-Simulation Web Front End (Design)")
add("callout", "[ASSUMED] STATUS",
    ["This section specifies the bridge between Module A and Module B. It is a design. It has not been implemented or tested, and no results in this report depend on it."])
add("h2", "9.1 User Flow")
add("bullets", [
    "The user opens a single web page and uploads a video file.",
    "The server validates the file, samples frames, runs the YOLOv8n detector and returns the per-frame count series, the mean and the proposed population N.",
    "The user reviews or adjusts N, then selects a layout (and optional layout parameters) on the same page.",
    "The page starts the simulation with the chosen layout, population and mode, and shows a link or embedded view of the result.",
])
add("h2", "9.2 Interfaces")
add("table", ["Step", "Interface", "Input", "Output"], [
    ["Upload and count", "POST /api/count", "Video file (limited size and duration)", "Per-frame counts, mean, proposed N, detector confidence setting"],
    ["Configure", "GET /api/layouts", "none", "Layout families and their parameters"],
    ["Simulate", "POST /api/simulate", "layout, N, mode, seeds", "Run identifier and status"],
    ["Results", "GET /api/runs/{id}", "run identifier", "Metrics, ERSI, exports, preview links"],
], [0.17, 0.2, 0.28, 0.35], "Table 15. Proposed web interfaces [ASSUMED].")
add("h2", "9.3 Population Range and Performance")
add("p", "The simulation engine was profiled only up to N = 50 (Section 6.4), and the Social Force baseline up to N = 32. A conservative initial upper bound of "
    "N = 100 is therefore proposed, with a visible warning when the video estimate exceeds the profiled range, and a minimum of N = 1. "
    "Raising the cap should follow profiling at larger populations.")
add("h2", "9.4 Safety and Robustness Considerations")
add("bullets", [
    "Restrict accepted file types and sizes, decode with a bounded number of frames and a time limit, and store uploads temporarily with automatic deletion.",
    "Never pass user-supplied strings into shell commands: layout names and numeric parameters are validated against an allow-list before launching a run.",
    "Report estimation uncertainty. The known positive counting bias of the detector on sparse scenes should be displayed next to the estimate.",
    "Fail visibly: if no frames decode or no person is detected, return an error rather than a silent default population.",
    "Privacy: videos may contain identifiable people, so they should not be retained or sent to third parties.",
])

# ---------------------------------------------------------------- 10 Verification
add("h1", "10. Verification and Testing")
add("bullets", [
    "**Zero simulation mutation:** engine state is invariant before and after ingestion (tested).",
    "**Leak-free evaluation:** evaluation samples enforce history at or before the reference time and ground truth after it.",
    "**Isolated randomness:** diffusion sampling uses local generators, so global random state is untouched.",
    "**Independent recalculation:** all 12 ERSI rows and all 15 Delta rows of the layout benchmark were independently recomputed within tolerance.",
    "**Identical-sample check:** the four predictors evaluated the same 2,350 sample IDs with zero failures.",
    "**Test suite:** the delivery document records 247 passing tests at freeze [REPORTED]. In this work the 62 visualisation and integrated-application tests were re-run and pass [VERIFIED].",
])
add("p", "The model benchmark's own verdict is MODEL_BENCHMARK_PARTIALLY_VERIFIED because Trajectron++, the layout-conditioned MID and the Stanford Drone "
    "Dataset could not be evaluated.")

# ---------------------------------------------------------------- 11 Limitations
add("h1", "11. Limitations and Threats to Validity")
add("bullets", [
    "**Population estimate quality:** the detector was validated on sparse video only and overcounts slightly (+1.29 per frame on PETS-2009). The mean of counts hides crowd dynamics in clips where people enter or leave.",
    "**Bridge not built:** the upload-to-simulation path is a design. Its end-to-end accuracy is unknown.",
    "**Prediction accuracy:** constant velocity beats the learned models on four of five scenes. MID is valuable for multi-modal and obstacle-aware sampling, not for lower ordinary error.",
    "**Real-world generalisation:** diffusion models were trained on ETH/UCY and synthetic data. No real evacuation dataset was available.",
    "**ERSI is provisional:** equal weights, uncalibrated thresholds, no smoke or visibility physics.",
    "**Simulator-relative safety metrics:** the safety-layer ADE and FDE improvements reflect alignment with walkable geometry, not real-world accuracy.",
    "**Layout coverage:** corridor_network is not supported by the MID adapter; Trajectron++ and the layout-conditioned MID were not evaluated.",
    "**Hardware dependence:** latency numbers are single-sample CPU measurements on one machine.",
    "**Engine scope:** the engine does not emit discrete door-crossing events, so exit throughput in earlier studies was marked unavailable; the Social Force baseline supplies throughput in the layout study.",
])

# ---------------------------------------------------------------- 12 Conclusion
add("h1", "12. Conclusion and Future Work")
add("p", "GenEvac-Sentinel now provides a verified simulation, prediction and analytics stack with four procedural layouts, honest benchmarking, a "
    "safety layer, a transparent route-safety index and an interactive visual application. Module A contributes a fine-tuned person detector with "
    "documented accuracy and bias, which, combined with a mean-of-counts rule, defines how a video becomes a simulation population.")
add("p", "Recommended next steps:")
add("bullets", [
    "Implement the upload page and counting API, then measure end-to-end population error on real clips with known counts.",
    "Calibrate or bias-correct the detector count on moderate and dense footage, or switch to the density model above a count threshold.",
    "Profile the engine beyond N = 50 and set the population cap from data.",
    "Extend the MID adapter to non-rectangular layouts such as the T-junction corridor network.",
    "Calibrate ERSI weights against labelled evacuation safety outcomes when such data becomes available.",
    "Evaluate Trajectron++ and a trained layout-conditioned MID once checkpoints are available.",
])

# ---------------------------------------------------------------- Appendices
add("h1", "Appendix A: Reproduction Commands")
add("code", "# Environment\n"
            "pip install -e .\n"
            "pip install pygame torch\n\n"
            "# Interactive application (layout, population and mode from the terminal)\n"
            "PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app \\\n"
            "    --layout bottleneck --population 40 --mode prediction\n\n"
            "# Graphical layout selector\n"
            "PYTHONPATH=src /opt/anaconda3/bin/python3 -m genevac.visualization.integrated_app --launcher\n\n"
            "# Headless scenario\n"
            "python scripts/run_simulation.py --scenario data/scenarios/sample_hallway.json\n\n"
            "# Four-layout metrics and model benchmarks\n"
            "python scripts/run_4layout_paper_metrics.py\n"
            "python scripts/run_synchronized_benchmark.py\n\n"
            "# Tests\n"
            "pytest")
add("h1", "Appendix B: Artifact and Traceability Reference")
add("table", ["Topic", "Location"], [
    ["Model accuracy, coverage, latency, safety", "results/model_benchmark/*.csv and benchmark_metadata.json"],
    ["Raw latency observations (9,440)", "results/model_benchmark/raw_latency.csv"],
    ["Four-layout SFM, ERSI, delta, safety", "results/layout_4family_benchmark/*.csv"],
    ["Figures", "results/model_benchmark/figures/"],
    ["Model benchmark report", "docs/reports/MODULE_B_MODEL_BENCHMARK_REPORT.md"],
    ["Four-layout metrics report", "docs/reports/MODULE_B_4LAYOUT_METRICS_AND_TRACEABILITY_REPORT.md"],
    ["Module B delivery and phases", "docs/GENEVAC_SENTINEL_FINAL_DELIVERY.md"],
    ["Module A technical report", "GenEvac_ModuleA_Research_Technical_Report.docx (outside this repository)"],
], [0.38, 0.62], "Table 16. Where each result comes from.")
add("h1", "Appendix C: Glossary")
add("table", ["Term", "Meaning"], [
    ["ADE / FDE", "Average / Final Displacement Error between predicted and true trajectory (metres)"],
    ["Best-of-K (oracle)", "Error of the best of K samples, chosen using the ground truth; optimistic"],
    ["ERSI", "Evacuation Route Safety Index, a provisional 0 to 100 route-safety score"],
    ["ETH/UCY", "Standard pedestrian trajectory benchmark (ETH, HOTEL, ZARA1, ZARA2, UNIV)"],
    ["LOSO", "Leave-one-scene-out evaluation"],
    ["MAE / RMSE", "Mean absolute error / root mean squared error"],
    ["MID", "Motion Indeterminacy Diffusion, a stochastic trajectory predictor"],
    ["SFM", "Social Force Model, used here as an evacuation simulator baseline"],
    ["YOLOv8n", "Lightweight object detector used for person counting"],
], [0.25, 0.75], "Table 17. Glossary.")
