%% make_figures.m  -  draws every data figure of the paper from the CSV files in figure_data/
% Usage: put this file next to the folder figure_data/ and run it in MATLAB (R2020a or newer).
% Each figure is saved as PNG (600 dpi) and PDF in the folder figures/.
% You can also run one figure at a time, e.g.  fig03();  after running the first section.
% The CSV files were exported from the experiment results (results_v4, results_v5, ...).

clear; close all;
global FD OUT
FD  = fullfile(fileparts(mfilename('fullpath')), 'figure_data');
OUT = fullfile(fileparts(mfilename('fullpath')), 'figures');
if ~exist(OUT, 'dir'); mkdir(OUT); end
set(groot, 'defaultAxesFontName', 'Times New Roman', 'defaultTextFontName', 'Times New Roman', ...
    'defaultAxesFontSize', 9, 'defaultLineLineWidth', 1);

fig02(); fig03(); fig04(); fig05(); fig06(); fig07(); fig08(); fig09(); fig10(); fig11();
disp('All figures written to figures/');

%% ---------------------------------------------------------------------------
function save_fig(h, name)
global OUT
try
    exportgraphics(h, fullfile(OUT, [name '.png']), 'Resolution', 600);
    exportgraphics(h, fullfile(OUT, [name '.pdf']), 'ContentType', 'vector');
catch
    print(h, fullfile(OUT, name), '-dpng', '-r600');
end
end

function T = rd(name)
global FD
T = readtable(fullfile(FD, name), 'TextType', 'string');
end

function lab = nice(m)
% readable model names
m = string(m);
map = ["ref_fp32","Reference FP32"; "ref_ptq8","PTQ int8"; "ref_qat8","QAT int8"; ...
       "pruned_fp32","Pruned FP32"; "pruned_int8","Pruned int8"; "distill_fp32","Distilled FP32"; ...
       "distill_int8","Distilled int8"; "proposed_fp32","Proposed FP32"; "proposed_int8","Proposed int8"; ...
       "ml_gbm","Gradient boosting"; "ml_gbm_32kB","Gradient boosting 32 kB"; "ml_rf","Random forest"; ...
       "ml_lda","LDA"; "ml_logreg","Logistic regression"];
lab = m;
for k = 1:size(map,1); lab(m == map(k,1)) = map(k,2); end
lab = strrep(lab, "_", " ");
end

%% Fig. 2 - beat, own template and difference for N, S, V, F
function fig02()
T = rd('fig02_beats.csv'); cls = ["N","S","V","F"];
names = ["Normal (N)","Supraventricular (S)","Ventricular (V)","Fusion (F)"];
h = figure('Units','centimeters','Position',[2 2 17 9]);
for k = 1:4
    subplot(2,4,k); hold on; box on;
    plot(T.t_ms, T.(cls(k)+"_beat"), 'k-');
    plot(T.t_ms, T.(cls(k)+"_template"), '--', 'Color', [0.45 0.45 0.45]);
    title(names(k)); xlim([-250 450]);
    if k == 1; ylabel('z-score'); legend({'beat','own template'}, 'Location','northeast', 'Box','off'); end
    subplot(2,4,4+k); hold on; box on;
    plot(T.t_ms, T.(cls(k)+"_difference"), 'k-'); yline(0, ':');
    xlim([-250 450]); xlabel('time from R-peak (ms)');
    if k == 1; ylabel('beat - template'); end
end
save_fig(h, 'Fig2_patient_adaptive_input');
end

%% Fig. 3 - per-class sensitivity and PPV on DS2 (32 kB, v4)
function fig03()
T = rd('fig03_ds2_classwise_v4.csv'); lab = nice(T.model);
h = figure('Units','centimeters','Position',[2 2 17 11]);
mets = ["Se_S","PPV_S","Se_V","PPV_V","Se_F","PPV_F"];
ttl  = ["S sensitivity","S PPV","V sensitivity","V PPV","F sensitivity","F PPV"];
for k = 1:6
    subplot(3,2,k); hold on; box on;
    y = 100*T.(mets(k)+"_mean"); e = 100*T.(mets(k)+"_std");
    b = bar(y, 0.7, 'FaceColor', [0.7 0.7 0.7]); b.FaceColor = 'flat';
    b.CData(end,:) = [0.2 0.2 0.2]; b.CData(end-1,:) = [0.45 0.45 0.45];
    errorbar(1:height(T), y, e, 'k.', 'LineWidth', 0.8);
    set(gca, 'XTick', 1:height(T), 'XTickLabel', lab, 'XTickLabelRotation', 35);
    ylabel('%'); title(ttl(k)); ylim([0 100]);
end
save_fig(h, 'Fig3_classwise_DS2');
end

%% Fig. 4 - RQ1 forest plot: signed change in S sensitivity and hidden loss, with 95% CI
function fig04()
T = rd('fig04_rq1_ci.csv');
settings = ["DS2_32kB","SVDB_32kB","DS2_8kB","DS2_8kB_v5"];
ttl = ["MIT-BIH DS2, 32 kB","SVDB (external), 32 kB","MIT-BIH DS2, 8 kB","DS2, 8 kB, extra training (v5)"];
h = figure('Units','centimeters','Position',[2 2 17 12]);
for k = 1:4
    subplot(2,2,k); hold on; box on;
    S = T(T.setting == settings(k) & T.stat == "dSe_S", :);
    H = T(T.setting == settings(k) & T.stat == "H_S", :);
    n = height(S); y = 1:n;
    errorbar(100*S.mean, y-0.15, 100*(S.mean-S.ci_lo), 100*(S.ci_hi-S.mean), 'horizontal', 'ko', 'MarkerFaceColor','k', 'MarkerSize',4);
    errorbar(100*H.mean, y+0.15, 100*(H.mean-H.ci_lo), 100*(H.ci_hi-H.mean), 'horizontal', 'ks', 'MarkerFaceColor','w', 'MarkerSize',4);
    xline(0, '-'); set(gca, 'YTick', y, 'YTickLabel', nice(S.model), 'YDir','reverse');
    xlabel('percentage points'); title(ttl(k));
    if k == 1; legend({'\DeltaSe_S','hidden loss H_S'}, 'Location','southeast','Box','off'); end
end
save_fig(h, 'Fig4_RQ1_hidden_loss');
end

%% Fig. 5 - RQ2 forest plot: F1_S(proposed int8) - F1_S(each compressed model)
function fig05()
T = rd('fig05_rq2_ci.csv');
settings = ["DS2_32kB_v4","DS2_8kB_v4","INCART_v4","DS2_8kB_v5","INCART_v5"];
ttl = ["DS2, 32 kB","DS2, 8 kB","INCART, 32 kB","DS2, 8 kB (v5)","INCART, 32 kB (v5)"];
h = figure('Units','centimeters','Position',[2 2 17 13]);
for k = 1:5
    subplot(3,2,k); hold on; box on;
    S = T(T.setting == settings(k), :); y = 1:height(S);
    errorbar(100*S.mean, y, 100*(S.mean-S.ci_lo), 100*(S.ci_hi-S.mean), 'horizontal', 'ko', 'MarkerFaceColor','k','MarkerSize',4);
    xline(0,'-'); set(gca,'YTick',y,'YTickLabel',"vs " + nice(S.model),'YDir','reverse');
    xlabel('\DeltaF1_S (points)'); title(ttl(k));
end
save_fig(h, 'Fig5_RQ2_build_small');
end

%% Fig. 6 - per-patient S sensitivity (DS2 patients with >= 10 S beats)
function fig06()
T = rd('fig06_per_patient_S.csv');
rows = {["v4","ref_fp32"],["v4","ref_ptq8"],["v4","pruned_int8"],["v4","distill_int8"],["v3","proposed_int8"],["v4","proposed_int8"],["v5","proposed_int8"]};
rl = ["Reference FP32","PTQ int8","Pruned int8","Distilled int8","Proposed int8 (v3)","Proposed int8 (v4)","Proposed int8 (v5)"];
pts = unique(T.patient(T.version=="v4")); M = nan(numel(rows), numel(pts)); nS = zeros(1,numel(pts));
for r = 1:numel(rows)
    for p = 1:numel(pts)
        s = T(T.version==rows{r}(1) & T.model==rows{r}(2) & T.patient==pts(p), :);
        if ~isempty(s); M(r,p) = 100*s.Se_S(1); nS(p) = s.n_S(1); end
    end
end
h = figure('Units','centimeters','Position',[2 2 17 8]);
imagesc(M); colormap(flipud(gray)); caxis([0 100]); cb = colorbar; cb.Label.String = 'S sensitivity (%)';
for r = 1:size(M,1); for p = 1:size(M,2)
    if M(r,p) > 55; c = 'w'; else; c = 'k'; end
    text(p, r, sprintf('%.0f', M(r,p)), 'HorizontalAlignment','center', 'Color', c, 'FontSize', 8);
end; end
set(gca,'XTick',1:numel(pts),'XTickLabel',compose("%d (n=%d)",pts,nS'),'XTickLabelRotation',30,'YTick',1:numel(rl),'YTickLabel',rl);
xlabel('DS2 patient (number of S beats)');
save_fig(h, 'Fig6_per_patient_S');
end

%% Fig. 7 - size versus macro-F1 over S and V (DS2)
function fig07()
T = rd('fig07_size_performance.csv');
h = figure('Units','centimeters','Position',[2 2 12 9]); hold on; box on;
c32 = T.budget=="32kB"; c8 = T.budget=="8kB"; cb = T.family=="classic ML";
scatter(T.size_kB(c32), T.macroF1_SV(c32), 30, 'k', 'filled');
scatter(T.size_kB(c8),  T.macroF1_SV(c8),  30, 'k');
scatter(T.size_kB(cb),  T.macroF1_SV(cb),  36, 'k', '^');
text(T.size_kB*1.08, T.macroF1_SV, nice(T.model), 'FontSize', 7);
xline(32,':'); xline(8,':'); set(gca,'XScale','log');
xlabel('model size (kB, log scale)'); ylabel('macro-F1 over S and V');
legend({'32 kB variants','8 kB variants','classic ML'}, 'Location','southeast','Box','off');
save_fig(h, 'Fig7_size_performance');
end

%% Fig. 8 - ablation of the proposed model (int8, DS2)
function fig08()
T = rd('fig08_ablation.csv'); T = T(endsWith(T.model,"_int8"), :);
cfg = ["full","raw_beat","no_irr","no_med","v3_inputs","no_context","plain_loss","focal_loss"];
lab = ["full model","raw beat","no irregularity","no medians","v3 inputs","no context","plain loss","focal loss"];
M = zeros(numel(cfg),4); E = M; mets = ["Se_S","PPV_S","F1_V","Se_F"];
for k = 1:numel(cfg)
    r = T(T.model == "abl_"+cfg(k)+"_int8", :);
    for j = 1:4; M(k,j) = 100*r.(mets(j)+"_mean"); E(k,j) = 100*r.(mets(j)+"_std"); end
end
h = figure('Units','centimeters','Position',[2 2 17 8]);
b = bar(M, 'grouped'); hold on; box on;
gr = [0.15 0.15 0.15; 0.45 0.45 0.45; 0.7 0.7 0.7; 0.9 0.9 0.9];
for j = 1:4; b(j).FaceColor = gr(j,:); errorbar(b(j).XEndPoints, M(:,j), E(:,j), 'k.', 'LineWidth', 0.6); end
set(gca,'XTick',1:numel(cfg),'XTickLabel',lab,'XTickLabelRotation',25); ylabel('%');
legend({'S sensitivity','S PPV','V F1','F sensitivity'}, 'Location','northoutside','Orientation','horizontal','Box','off');
save_fig(h, 'Fig8_ablation');
end

%% Fig. 9 - SHAP: (a) most important inputs per class, (b) why S beats are missed
function fig09()
h = figure('Units','centimeters','Position',[2 2 17 14]);
cls = ["S","V","F"];
for k = 1:3
    T = rd("fig09a_shap_"+cls(k)+".csv"); T = sortrows(T, 'mean_abs', 'descend'); T = T(1:min(8,height(T)), :);
    subplot(2,3,k); barh(flipud(T.mean_abs), 'FaceColor', [0.4 0.4 0.4]); box on;
    set(gca,'YTick',1:height(T),'YTickLabel',flipud(strrep(T.feature,"_","\_")),'FontSize',7);
    xlabel('mean |SHAP|'); title("("+char('a'+k-1)+") "+cls(k)+" beats");
end
T = rd('fig09b_shap_S_groups.csv');
grp = ["S detected","S missed","S, patient 232","S, patient 222","S, other patients"];
col = ["S_detected","S_missed","S_patient_232","S_patient_222","S_other_patients"];
v = zeros(height(T), numel(grp)); for j = 1:numel(grp); v(:,j) = T.(col(j)); end
[~, idx] = sort(max(abs(v),[],2), 'descend'); idx = idx(1:10);
subplot(2,3,[4 5 6]); b = barh(v(flipud(idx),:), 'grouped'); box on;
gr = linspace(0.1,0.9,numel(grp)); for j = 1:numel(grp); b(j).FaceColor = gr(j)*[1 1 1]; end
set(gca,'YTick',1:10,'YTickLabel',strrep(T.feature(flipud(idx)),"_","\_"),'FontSize',7); xline(0,'-');
xlabel('mean signed SHAP towards class S'); title('(d) why S beats are detected or missed');
legend(grp,'Location','southeast','Box','off','FontSize',7);
save_fig(h, 'Fig9_SHAP');
end

%% Fig. 10 - alarm layer: AF episodes and VT runs (DS2, v4)
function fig10()
T = rd('fig10_alarms_v4.csv'); T = T(T.model ~= "oracle_true_labels", :);
order = ["ref_fp32","ref_ptq8","ref_qat8","pruned_fp32","pruned_int8","distill_fp32","distill_int8","proposed_fp32","proposed_int8"];
[~, ia] = ismember(order, T.model); T = T(ia(ia>0), :);
h = figure('Units','centimeters','Position',[2 2 17 7]);
subplot(1,2,1); b = bar(100*[T.AF_episode_Se_mean, T.VT_run_Se_mean], 'grouped'); box on;
b(1).FaceColor = [0.3 0.3 0.3]; b(2).FaceColor = [0.75 0.75 0.75];
set(gca,'XTick',1:height(T),'XTickLabel',nice(T.model),'XTickLabelRotation',35); ylabel('%'); ylim([0 100]);
legend({'AF episodes detected','VT runs detected'},'Location','southeast','Box','off'); title('(a) alarm sensitivity');
subplot(1,2,2); b = bar([T.AF_FA_per_h_mean, T.VT_false_runs_per_h_mean], 'grouped'); box on;
b(1).FaceColor = [0.3 0.3 0.3]; b(2).FaceColor = [0.75 0.75 0.75];
set(gca,'XTick',1:height(T),'XTickLabel',nice(T.model),'XTickLabelRotation',35); ylabel('false alarms per hour');
legend({'AF','VT'},'Location','northeast','Box','off'); title('(b) false alarms');
save_fig(h, 'Fig10_alarms');
end

%% Fig. 11 - standard protocol (v4) versus extra training data (v5)
function fig11()
T = rd('fig11_v4_v5.csv'); m = ["ref_fp32","distill_int8","pruned_int8","proposed_int8"];
mets = ["Se_S","PPV_S","F1_V","acc"]; ttl = ["S sensitivity","S PPV","V F1","accuracy"];
h = figure('Units','centimeters','Position',[2 2 17 10]);
tests = ["DS2","INCART"];
for t = 1:2
    for k = 1:4
        subplot(2,4,(t-1)*4+k); hold on; box on;
        y = zeros(numel(m),2);
        for i = 1:numel(m)
            y(i,1) = 100*T.(mets(k)+"_mean")(T.version=="v4" & T.test==tests(t) & T.model==m(i));
            y(i,2) = 100*T.(mets(k)+"_mean")(T.version=="v5" & T.test==tests(t) & T.model==m(i));
        end
        b = bar(y); b(1).FaceColor = [0.75 0.75 0.75]; b(2).FaceColor = [0.25 0.25 0.25];
        set(gca,'XTick',1:numel(m),'XTickLabel',nice(m),'XTickLabelRotation',40,'FontSize',7);
        title(tests(t)+": "+ttl(k)); ylabel('%');
        if t==1 && k==1; legend({'v4 (DS1)','v5 (DS1+SVDB)'},'Location','northwest','Box','off'); end
    end
end
save_fig(h, 'Fig11_v4_vs_v5');
end
