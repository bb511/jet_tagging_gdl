#!/usr/bin/env bash
# ========================================================================
# SYNTHESIS COMMANDS
# ========================================================================
# The FPGA implementations of the quantised designs of the paper's tables by
# scripts/synthesis/synthesise_vn.py: nineteen hls4ml designs and four
# top-tagging designs at a 5 ns clock, then two hls4ml designs at the
# published JEDI-linear's 2 ns pipelining.
# Each block reads what one evaluation of the quantised catalogues
# (scripts/experiments/hls4ml/run{jedi_linear,vn}_hgq_eval.sh and
# scripts/experiments/top_tagging/quantised/) leaves in its outputs/: the
# export main_hgq/ and the probe's main.npz. It writes the Verilog project
# prj/, check.json and one row of synthesis.csv to logs/synthesis/<design>/,
# where <design> names the constituent count, the architecture, the inputs
# and the pick of the evaluation.
# --method0 and --hard-dc are the setting that synthesise_vn.py
# --estimate-only chose for the picked checkpoint at the same cut-off, clock
# uncertainty and --ternary: the fewest pipeline stages, then the shortest
# delay.
# A command needs Vivado and Verilator on PATH unless --no-vivado or
# --no-cosim skips them. On a host without Vivado, add --no-vivado, run Vivado
# in <out>/prj as the log says, and append the row with synthesise_vn.py
# --out <out> --report-only.
# The paper's latency ablation and the vector-neuron designs of its 2 ns
# comparison have no block: their options were not kept.
#
# Every command is commented out: copy one to run it by hand.

# ========================================================================
# hls4ml  nconst=16
# ========================================================================

# ------------------------------------------------------------------------
# n16_jedi_fullaxis_trainedwords_target57237
# JEDI-linear, full axis, trained words; the checkpoint nearest the published design's 57 237 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_axis_trained_allepochs_target57237/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_axis_trained_allepochs_target57237/outputs/main.npz \
#     --out logs/synthesis/n16_jedi_fullaxis_trainedwords_target57237 \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n16_jedi_fullaxis_trainedwords_best100ns
# JEDI-linear, full axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_axis_trained_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_axis_trained_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n16_jedi_fullaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n16_vn_fullaxis_trainedwords_best100ns
# vector neurons, full axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/vn_hgq/nconst16/baseline_axis_a2_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n16_vn_fullaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 1

# ------------------------------------------------------------------------
# n16_jedi_keptaxis_triggerwords_target57237
# JEDI-linear, kept axis, trigger words; the checkpoint nearest the published design's 57 237 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_words_allepochs_target57237/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_words_allepochs_target57237/outputs/main.npz \
#     --out logs/synthesis/n16_jedi_keptaxis_triggerwords_target57237 \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc-pdc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n16_jedi_keptaxis_triggerwords_best100ns
# JEDI-linear, kept axis, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_words_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_words_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n16_jedi_keptaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc-pdc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n16_vn_noaxis_triggerwords_best100ns
# vector neurons, leader-relative angles, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/vn_hgq/nconst16/baseline_nogate_h32_nostream_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n16_vn_noaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc-pdc \
#     --hard-dc 0

# ========================================================================
# hls4ml  nconst=50
# ========================================================================

# ------------------------------------------------------------------------
# n50_jedi_fullaxis_trainedwords_target102664
# JEDI-linear, full axis, trained words; the checkpoint nearest the published design's 102 664 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_axis_trained_allepochs_target102664/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_axis_trained_allepochs_target102664/outputs/main.npz \
#     --out logs/synthesis/n50_jedi_fullaxis_trainedwords_target102664 \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc-pdc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n50_jedi_fullaxis_trainedwords_best100ns
# JEDI-linear, full axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_axis_trained_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_axis_trained_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n50_jedi_fullaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc-pdc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n50_vn_fullaxis_trainedwords_best100ns
# vector neurons, full axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n50_vn_fullaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n50_jedi_keptaxis_triggerwords_target102664
# JEDI-linear, kept axis, trigger words; the checkpoint nearest the published design's 102 664 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_kept_words_allepochs_target102664/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_kept_words_allepochs_target102664/outputs/main.npz \
#     --out logs/synthesis/n50_jedi_keptaxis_triggerwords_target102664 \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n50_jedi_keptaxis_triggerwords_best100ns
# JEDI-linear, kept axis, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_kept_words_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst50/baseline_kept_words_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n50_jedi_keptaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc-pdc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n50_vn_noaxis_triggerwords_best100ns
# vector neurons, leader-relative angles, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/vn_hgq/nconst50/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n50_vn_noaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc \
#     --hard-dc 1

# ========================================================================
# hls4ml  nconst=150
# ========================================================================

# ------------------------------------------------------------------------
# n150_jedi_fullaxis_trainedwords_target144427
# JEDI-linear, full axis, trained words; the checkpoint nearest the published design's 144 427 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_axis_trained_allepochs_target144427/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_axis_trained_allepochs_target144427/outputs/main.npz \
#     --out logs/synthesis/n150_jedi_fullaxis_trainedwords_target144427 \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n150_jedi_fullaxis_trainedwords_best100ns
# JEDI-linear, full axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_axis_trained_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_axis_trained_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n150_jedi_fullaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc \
#     --hard-dc 1

# ------------------------------------------------------------------------
# n150_vn_fullaxis_trainedwords_best100ns
# vector neurons, full axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n150_vn_fullaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n150_jedi_keptaxis_triggerwords_target144427
# JEDI-linear, kept axis, trigger words; the checkpoint nearest the published design's 144 427 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_kept_words_allepochs_target144427/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_kept_words_allepochs_target144427/outputs/main.npz \
#     --out logs/synthesis/n150_jedi_keptaxis_triggerwords_target144427 \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n150_jedi_keptaxis_triggerwords_best100ns
# JEDI-linear, kept axis, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_kept_words_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst150/baseline_kept_words_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n150_jedi_keptaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n150_vn_noaxis_triggerwords_best100ns
# vector neurons, leader-relative angles, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n150_vn_noaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc \
#     --hard-dc 1

# ------------------------------------------------------------------------
# n150_vn_fullaxis_trainedwords_best95ns
# vector neurons, full axis, trained words; the most accurate checkpoint estimated within 95 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best95ns/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/vn_hgq/nconst150/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best95ns/outputs/main.npz \
#     --out logs/synthesis/n150_vn_fullaxis_trainedwords_best95ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 mc \
#     --hard-dc 0 \
#     --no-cosim

# ========================================================================
# top tagging  nconst=100
# ========================================================================

# ------------------------------------------------------------------------
# n100_jedi_keptaxis_trainedwords_best100ns
# JEDI-linear, kept axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/top_tagging/jedi_linear_hgq/nconst100/baseline_kept_trained_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/top_tagging/jedi_linear_hgq/nconst100/baseline_kept_trained_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n100_jedi_keptaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 0

# ------------------------------------------------------------------------
# n100_jedi_keptaxis_triggerwords_best100ns
# JEDI-linear, kept axis, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/top_tagging/jedi_linear_hgq/nconst100/baseline_kept_words_allepochs_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/top_tagging/jedi_linear_hgq/nconst100/baseline_kept_words_allepochs_best100ns/outputs/main.npz \
#     --out logs/synthesis/n100_jedi_keptaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 1

# ------------------------------------------------------------------------
# n100_vn_keptaxis_trainedwords_best100ns
# vector neurons, kept axis, trained words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/top_tagging/vn_hgq/nconst100/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/top_tagging/vn_hgq/nconst100/baseline_cheap_axis_h32_foldtrn_trainedwords_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n100_vn_keptaxis_trainedwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc-pdc \
#     --hard-dc 1

# ------------------------------------------------------------------------
# n100_vn_noaxis_triggerwords_best100ns
# vector neurons, leader-relative angles, trigger words; the most accurate checkpoint estimated within 100 ns
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/top_tagging/vn_hgq/nconst100/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main_hgq \
#     --outputs-npz logs/eval/top_tagging/vn_hgq/nconst100/baseline_cheap_h32_foldtrn_jedirecipe_lr1e-3_everyepoch_best100ns/outputs/main.npz \
#     --out logs/synthesis/n100_vn_noaxis_triggerwords_best100ns \
#     --latency-cutoff 4.2 \
#     --clock-uncertainty 0.02 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 1

# ========================================================================
# JEDI-linear's pipelining at a 2 ns clock
# ========================================================================
# The published JEDI-linear places a register after every two adders at a
# 2 ns clock with no clock uncertainty; alkaid's delay model reaches two
# adders at a cut-off of about 2.7 ns. Its Vivado script is alkaid's without
# the -directive AreaOptimized_High of synth_design, which sed removes before
# Vivado runs. The two blocks rebuild the nconst=16 designs nearest the
# published EBOPs. The original 2 ns builds recorded no --hard-dc: these take
# the 5 ns block's, whose alkaid cost equals theirs. The clock uncertainty of 0
# is the published flow's.

# ------------------------------------------------------------------------
# n16_jedi_fullaxis_trainedwords_target57237_2ns
# JEDI-linear, full axis, trained words; the checkpoint nearest the published design's 57 237 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_axis_trained_allepochs_target57237/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_axis_trained_allepochs_target57237/outputs/main.npz \
#     --out logs/synthesis/n16_jedi_fullaxis_trainedwords_target57237_2ns \
#     --clock 2 \
#     --latency-cutoff 2.7 \
#     --clock-uncertainty 0 \
#     --ternary aware \
#     --method0 wmc \
#     --hard-dc 0 \
#     --no-vivado
# sed -i 's/ -directive AreaOptimized_High//' \
#     logs/synthesis/n16_jedi_fullaxis_trainedwords_target57237_2ns/prj/build_vivado_prj.tcl
# (cd logs/synthesis/n16_jedi_fullaxis_trainedwords_target57237_2ns/prj && vivado -mode batch -nojournal -log vivado.log -source build_vivado_prj.tcl)
# python3 scripts/synthesis/synthesise_vn.py --out logs/synthesis/n16_jedi_fullaxis_trainedwords_target57237_2ns --report-only

# ------------------------------------------------------------------------
# n16_jedi_keptaxis_triggerwords_target57237_2ns
# JEDI-linear, kept axis, trigger words; the checkpoint nearest the published design's 57 237 EBOPs
# ------------------------------------------------------------------------
# python3 scripts/synthesis/synthesise_vn.py \
#     --export-dir logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_words_allepochs_target57237/outputs/main_hgq \
#     --outputs-npz logs/eval/hls4ml/jedi_linear_hgq/nconst16/baseline_kept_words_allepochs_target57237/outputs/main.npz \
#     --out logs/synthesis/n16_jedi_keptaxis_triggerwords_target57237_2ns \
#     --clock 2 \
#     --latency-cutoff 2.7 \
#     --clock-uncertainty 0 \
#     --ternary aware \
#     --method0 wmc-pdc \
#     --hard-dc 0 \
#     --no-vivado
# sed -i 's/ -directive AreaOptimized_High//' \
#     logs/synthesis/n16_jedi_keptaxis_triggerwords_target57237_2ns/prj/build_vivado_prj.tcl
# (cd logs/synthesis/n16_jedi_keptaxis_triggerwords_target57237_2ns/prj && vivado -mode batch -nojournal -log vivado.log -source build_vivado_prj.tcl)
# python3 scripts/synthesis/synthesise_vn.py --out logs/synthesis/n16_jedi_keptaxis_triggerwords_target57237_2ns --report-only
