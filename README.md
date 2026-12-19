# Dual-Branch Online Signature Verification Model

A small neural model (66,312 parameters) that answers one question:

> Was this signature written by the person who wrote the five enrolment signatures?

It works on *online* (dynamic) signatures: the pen trajectory together with pressure and timing, as recorded by a tablet or a touch panel.
The model outputs a single score. **A larger score means the signature is more likely a forgery.**

![Equal error rate of the dual-branch model and of classical DTW on five public datasets](figures/eer_by_dataset.png)

*Equal error rate against skilled forgeries on five public datasets, with five enrolment signatures per writer. Classical DTW uses the same features, folds and enrolment signatures. Protocol and full tables: [section 8](#8-results).*

| In this repository | Contents |
|---|---|
| `core/sigver.py` | the model in TensorFlow: data preparation, both branches, training and cross-validation ([section 10](#10-training-code)) |
| `core/lab/build_online_generic.py` | conversion of SigComp2011 and SignEEG to the same format |
| `core/sig_dual.py` | enrolment and scoring in plain NumPy, for use with trained weights ([section 9](#9-reference-implementation)) |
| `figures/` | the figures of this document |

The datasets and the trained weights are not included.

## 1. Overview

The model consists of two small networks that are trained separately. Their scores are added at the end.

| Branch | Parameters | What it does |
|---|---|---|
| Alignment branch | 12,547 | Aligns the query signature to each enrolment signature with a differentiable attention, turns the alignment into a map of local differences, and compares those differences with how much this writer normally varies at the same place. |
| Habit branch | 53,765 | Learns from the five enrolment signatures how this writer moves (speed, pressure) through each part of the shape, then checks at every position whether the query looks like the writer or like someone copying the shape. |

Properties that shaped the design:

- **Writer-independent.** The networks are trained once on a pool of writers. A new user only signs five times; nothing is retrained or fine-tuned for that user.
- **No dynamic time warping (DTW) at inference.** Alignment is done by attention inside the network. DTW appears in this document only as a baseline.
- **Pressure is an input.** It is standardised per signature, so its absolute scale does not matter.
- **Small and simple to run.** The only recurrent layer is a unidirectional LSTM. Enrolment is a closed-form computation, not gradient training. Every operation is a convolution, a matrix product or a point-wise function, and no loop depends on the data.

<p align="center"><img src="figures/architecture.png" width="700" alt="Architecture: the signature is resampled in two ways; the time-resampled view feeds the alignment branch, the arc-length view feeds the habit branch, and the two scores are added"></p>

## 2. Input and the two views

### 2.1 Raw signature

A signature is a list of sample points taken while the pen (or finger) touches the surface.

| Field | Meaning |
|---|---|
| x, y | position |
| pressure | pen or finger pressure reading; larger means more force |
| time | milliseconds since the first point, including the time spent with the pen lifted |
| stroke start | 1 for the first point after a pen lift, otherwise 0 |

The same signature is sampled in two different ways. Each view emphasises different information.

### 2.2 Time-resampled view (alignment branch)

The points are resampled by linear interpolation to 256 points, evenly spaced along the sample sequence (evenly spaced in time for a constant sampling rate). Thirteen features are computed at each point.

| # | Feature | Definition |
|---|---|---|
| 1–2 | X, Y | position, with the mean of the signature subtracted |
| 3 | P | pressure, standardised per signature (zero mean, unit standard deviation) |
| 4–5 | ΔX, ΔY | first difference of position |
| 6 | ΔP | first difference of the standardised pressure |
| 7–8 | Δ²X, Δ²Y | second difference of position |
| 9 | v | speed, the length of (ΔX, ΔY) |
| 10 | a | length of (Δ²X, Δ²Y) |
| 11–12 | cos, sin | ΔX / v and ΔY / v |
| 13 | κ | curvature (ΔX·Δ²Y − ΔY·Δ²X) / v³, clipped to ±10 |

The features are then standardised channel by channel, clipped to ±2 and averaged in pairs, which gives **128 steps × 13 features**.
The logarithm of the total duration, D, is kept as a separate number.

The standardisation uses a mean and a standard deviation per channel. In the reference implementation these are computed from the user's own five enrolment signatures and then kept fixed, so no device-specific calibration is needed. In the cross-validation experiments of section 8 they were computed from the training writers of the same dataset; the difference between the two choices is within noise (section 8.8).

### 2.3 Arc-length view (habit branch)

The trajectory is cut into 256 segments of equal ink length. Position *t* therefore always refers to the same part of the shape, however fast or slowly it was written, and the speed becomes a separate signal.

| Group | Channels | Meaning |
|---|---|---|
| Shape (3) | sin θ, cos θ, turning angle | what the signature looks like; independent of size and position |
| Dynamics (4) | log step time relative to the median step time, its change, pressure (standardised per signature), pen-lift flag | how this part was written |
| Global (7) | log total time; mean and standard deviation of the log step time; log mean pressure; log standard deviation of pressure; log ink length; log coefficient of variation of pressure | overall speed, force and length |

Keeping shape and dynamics apart is the premise of the habit branch: a forger can see the shape, whereas the dynamics are harder to imitate.

## 3. Alignment branch (12,547 parameters)

For every pair of one enrolment signature *i* (the template) and the query *j*, the branch performs six steps. T = 128 is the number of steps.

**① Comparison features.** A one-dimensional convolution (kernel 7, 24 filters) turns every step into a 24-dimensional vector e(t). Its only job is to tell whether two steps belong to the same part of the signature.

**② Alignment attention.** The weight with which step *t* of the template is matched to step *s* of the query is

$$A_{ts} = \mathrm{softmax}_{s}\left(-\alpha\,\lVert e_i(t)-e_j(s)\rVert^2-\left(\frac{s-t}{wT}\right)^2\right)$$

The first term matches positions with similar features. The second term keeps the match from drifting too far. The sharpness α and the window width *w* are learned. This step replaces the dynamic programming of DTW: the whole matrix is computed at once and is differentiable, so *how to align* is trained together with everything else.

**③ Difference map.** The attention gives, for every template step, the aligned mean and mean square of the query features, the aligned position π(t) = Σ<sub>s</sub> A<sub>ts</sub> · s/T and its spread. From these the branch computes 31 channels:

- 13 signed differences (aligned query minus template), clipped to ±4;
- 13 root-mean-square differences, clipped to [0, 4];
- 5 rhythm channels: the local speed ratio *v* (its absolute value, its positive part and its raw value), the blur of the alignment, and the position shift.

The local speed ratio compares how long the query and the template spend on the same part:

$$v(t)=\log\frac{\pi(t+h)-\pi(t-h)}{2h/T}+(D_j-D_i),\qquad h=T/16$$

The channels are averaged over groups of four steps. The result is a 32 × 31 map: one axis is the part of the signature, the other is the kind of difference.

**④ Local personalisation.** Some writers never write a certain part the same way twice. Each difference *a* (the 13 RMS channels and four of the rhythm channels) is therefore divided by the usual difference between this template and the *other* enrolment signatures at the same segment:

$$\rho_{ji}=\log\frac{a_{ji}+0.05}{\bar a_i+0.05},\qquad \bar a_i=\mathrm{mean}_{k\neq i}\;a_{ki}$$

This step has no trainable parameters and uses only the five enrolment signatures. The map grows from 31 to 48 channels.

**⑤ Reading the differences.** Two convolutions (kernel 3, 24 filters) detect local patterns in the map. A unidirectional LSTM (24 units) accumulates them along the writing order. Eight attention heads each pick the segments that matter and pool a non-negative value, giving eight kinds of evidence that the query is unlike the template.

**⑥ Enrolment calibration.** For each kind of evidence *k*, the two most similar templates are averaged to give d<sub>k</sub>. The same quantity computed among the enrolment signatures (each one against the other four) gives a mean μ<sub>k</sub> and a standard deviation σ<sub>k</sub>. The branch score is

$$s_A=b+\sum_{k=1}^{8}\left(u_k\left[\log\frac{d_k}{\mu_k}\right]_{+}+v_k\log\mu_k+w_k\frac{\sigma_k}{\mu_k}\right)$$

Classical score normalisation uses a fixed formula on such statistics. Here the same statistics are kept, but their weights u, v, w are learned.

## 4. Habit branch (53,765 parameters)

The idea: for the same part of the same shape, the speed and the force a person habitually uses are harder to imitate than the shape itself.

**Encoders.** The three shape channels pass through four convolutions (32 filters; the first has stride 2, the last two are dilated) and become a 32-dimensional shape feature S<sub>t</sub> at each of 128 positions. The four dynamics channels pass through two convolutions and become a 12-dimensional dynamics feature d<sub>t</sub>. The two paths are completely separate: the shape feature never sees speed or pressure. A third, small encoder produces a 6-dimensional shape code used to measure how far the query shape is from the enrolled shape.

**Predicting dynamics from shape.** The regressor at each position is r<sub>t</sub> = [1, S<sub>t</sub>, φ(t)], 97 numbers in total, where φ(t) is a position code made of 64 Gaussian bumps. Two sets of linear weights are shared by all users:

- W<sub>pop</sub> predicts the dynamics of an *average writer* at this part of the shape;
- W<sub>copy</sub> predicts the dynamics of *someone copying* the shape.

**Enrolment: solving for the personal habit.** The weights of a new user are obtained directly from the five enrolment signatures:

$$W_u=W_{pop}+\left(\frac{1}{N}R^{\top}R+\Lambda\right)^{-1}\frac{1}{N}R^{\top}\left(D-R\,W_{pop}\right),\qquad N=5\times128$$

This is ridge regression that shrinks towards the average writer, which is what is needed when only five signatures are available. The shrinkage strengths in Λ are learned. The solution is closed-form: enrolment solves one 97 × 97 symmetric positive-definite system (Cholesky factorisation, single precision is sufficient) and needs no gradient steps. During training the gradient flows through this solution, which is how W<sub>pop</sub> and Λ are learned.

The residuals of the five enrolment signatures also give a per-position standard deviation σ<sub>own,t</sub>: how consistent this writer is at each part.

**Verification: the writer, or a copier?** At each position of the query the branch computes the standardised error against the writer's own habit, the standardised error against the copier model, and their log-likelihood ratio

$$\ell_t=\frac{1}{2}\left(z_{copy,t}^2-z_{own,t}^2\right)+\log\frac{\sigma_{copy}}{\sigma_{own,t}}$$

It also estimates where the observed dynamics lie on the line from the copier prediction (0) to the writer's own prediction (1), and how far the shape code is from the enrolled mean. Together these give 52 evidence channels per position.

**Read-out.** Two convolutions (kernel 5, 48 filters) read the evidence along the signature. Their mean and maximum over all positions are concatenated with summary statistics and with the seven global quantities, expressed as deviations from the enrolment signatures. A two-layer fully connected network (64 hidden units) outputs s<sub>H</sub>.

## 5. Final score

$$s=\frac{s_A}{\kappa_A}+0.6\,\frac{s_H}{\kappa_H}$$

κ<sub>A</sub> and κ<sub>H</sub> are the standard deviations of the two branch scores on genuine signatures, so that both terms have the same unit. The weight 0.6 was chosen on the MOBISIG development data only, without looking at SVC-2004; the error rate is almost flat for weights between 0.6 and 2.0.

Because the branches are trained separately and only their scores are added, we call this a dual-branch verification model rather than a single end-to-end network.

### 5.1 One genuine signature and one forgery

<p align="center"><img src="figures/walkthrough.png" width="780" alt="A genuine signature and a skilled forgery of the same writer at five stages of the model"></p>

The figure follows two signatures of one test writer through the model: writer 24 of SVC-2004 Task 2, who was not used for training. The example is not hand-picked. Among the SVC-2004 and MOBISIG test writers of one fold it is the writer whose separation between genuine and forged scores is the median, with the genuine signature and the forgery whose scores are the median.

1. **Trajectory.** Each position is coloured by the log-likelihood ratio ℓ<sub>t</sub> of the habit branch (section 4), averaged over the dynamics channels. Blue: the dynamics at this position fit the writer's own habit better. Red: they fit the copier model better.
2. **Input tensor** of the alignment branch, 128 steps × 13 features.
3. **Alignment attention** against the most similar enrolment signature (square root of the weights, to make weak matches visible). For the genuine signature the match follows one clean path. For the forgery the path is broken.
4. **Personalised difference map**: the 17 channels added by step ④ of section 3. Blue: this part differs less than the enrolment signatures differ among themselves. Red: it differs more.
5. **The eight kinds of evidence** as the ratio d<sub>k</sub> / μ<sub>k</sub> of step ⑥, on a logarithmic scale. For the genuine signature none exceeds the writer's usual level. For the forgery seven of the eight do.

### 5.2 All test writers of one fold

![t-SNE maps of the input features and of the evidence computed by the model, for 29 unseen writers](figures/tsne.png)

t-SNE maps of the same 1,191 query signatures of 29 unseen writers (one fold). Left: the input features. Each cluster is one writer, with genuine signatures and forgeries mixed. Right: the evidence computed by the model (the 8 values of the alignment branch and the 64 hidden units of the habit branch). Genuine signatures and forgeries fall on two sides, whoever the writer is. t-SNE only preserves which points are close to each other; distances between clusters carry no meaning.

## 6. Training

Training repeatedly replays the real task, *enrol five signatures, then verify some*, so the networks learn verification directly instead of learning to classify the writers of the training set. With y = 0 for genuine and y = 1 for forged, and BCE the binary cross-entropy:

$$L_A=\mathrm{BCE}(s_A,y)$$

$$L_H=\mathrm{BCE}(s_H,y)+0.3\,(E_{pop}+E_{copy}),\qquad E=\mathrm{mean}_t\frac{\lVert r_tW-d_t\rVert^2}{\mathrm{Var}(d)}$$

E<sub>pop</sub> uses W<sub>pop</sub> on genuine signatures only. E<sub>copy</sub> uses W<sub>copy</sub> on skilled forgeries only. In both terms the dynamics d<sub>t</sub> are treated as fixed targets (no gradient), so the network cannot lower the loss by making the dynamics easy to predict.

| Setting | Alignment branch | Habit branch |
|---|---|---|
| Writers per step | 24 | 32 |
| Samples per writer | 5 enrolment + 6 genuine + 6 skilled forgeries | 5 enrolment + 2 genuine + 2 skilled forgeries + 2 genuine signatures of other writers |
| Steps | 600 | 2,200 |
| Augmentation | none | 80 % of the genuine queries are replaced by slightly perturbed copies (rotation ±5°, scale ±10 %, smooth warping, speed ±15 %) |
| Regularisation | dropout 0.3, channel dropout 0.1, weight decay 0.01 | weight decay 0.01 |
| Learning rate | 3 × 10⁻³, 20 warm-up steps, then cosine decay | one-cycle schedule, peak 3 × 10⁻³ |

Both branches use AdamW with the gradient norm clipped to 1.

![Training curves of both branches: loss and equal error rate for training writers and for unseen writers](figures/training_curves.png)

Training curves of the first three folds (thick line: mean; band: minimum to maximum). Both lines are measured on the same 87 writers: once in a fold where they are used for training (grey), once in the fold where they are held out (coloured). The alignment branch ends at almost the same error rate for both (1.72 % and 1.82 %). The habit branch overfits: 1.53 % on training writers, 4.12 % on unseen writers.

## 7. Size and compute

| Alignment branch | Parameters | Habit branch | Parameters |
|---|---|---|---|
| Comparison features, Conv1D (k 7 × 24) | 2,184 | Shape trunk, 4 × Conv1D (32) | 16,160 |
| Alignment attention (sharpness, window) | 2 | Dynamics encoder, 2 layers | 1,956 |
| Local personalisation | 0 | Shape code, 2 layers | 742 |
| 2 × Conv1D (k 3 × 24) | 5,232 | Linear heads: average writer and copier | 2,328 |
| Unidirectional LSTM (24) | 4,704 | Shrinkage strengths and noise scales | 34 |
| Attention pooling and evidence | 400 | Read-out, 2 × Conv1D (k 5 × 48) | 24,096 |
| Enrolment calibration | 25 | Output, 2 dense layers | 8,449 |
| **Total** | **12,547** | **Total** | **53,765** |

Verifying one signature takes about 12.2 million multiply–add operations; enrolling a user takes about 43.4 million. Stored as float32, the weights occupy 259 KB.

## 8. Results

All numbers in this section are for the model alone: one model (no ensemble), five enrolment signatures, no additional decision logic.

### 8.1 Data

| Dataset | Capture | Writers | Genuine | Skilled forgeries |
|---|---|---|---|---|
| SVC-2004 Task 2 | tablet, pen | 40 | 800 | 800 |
| MOBISIG | tablet computer, finger | 83 | 3,735 | 1,660 |
| SigComp2011 Dutch | tablet, pen | 64 | 1,540 | 730 |
| SigComp2011 Chinese | tablet, pen | 20 | 449 | 890 |
| SignEEG | pen display | 70 | 1,030 | 998 |
| Total | | 277 | 7,554 | 5,078 |

All five provide X, Y and pressure. They are converted to the two views by the same code.

Three of the datasets are comparatively easy. Without any training, 13 crude quantities such as total time and mean speed already give an equal error rate of 2.3 % (Dutch), 2.3 % (Chinese) and 5.7 % (SignEEG); the same method gives 9.9 % on SVC-2004 and 10.7 % on MOBISIG. The main evidence therefore comes from SVC-2004 and MOBISIG.

For one SigComp2011 Chinese author (original id 011), twelve signatures labelled as forgeries are probably genuine: their point counts and pen-lift counts are close to the author's own, and this author has exactly twelve genuine signatures fewer than the others. All results keep the original labels. Excluding this author changes the overall EER from 2.05 % to 1.97 %.

### 8.2 Protocol

- **Writer-independent, 10-fold cross-validation.** Folds are split by writer. No signature of a test writer is used for training.
- **Negatives are skilled forgeries only**: the forger has seen the genuine signature and practised it. Random forgeries (another person's own signature) are much easier and are not reported.
- **Five enrolment signatures**, chosen in one of two ways, because the choice matters a great deal:

  | Name | Choice | Purpose |
  |---|---|---|
  | Spread | five signatures evenly spaced over the recording order | comparisons within this project |
  | Earliest five | the first five signatures recorded, written one after another | closest to real use, and the hardest |

- **Three random seeds** (42, 1, 2); results are mean ± standard deviation over seeds. Differences below 0.5 percentage points are treated as noise.
- **EER** (equal error rate): the error rate at the threshold where the false acceptance rate equals the false rejection rate. By default it is computed per fold and averaged. Numbers in parentheses use *one threshold shared by all test writers*, which is stricter.
- **ACC**: the accuracy at the best threshold of each fold, computed the same way for every method.
- **Classical DTW baseline**: no training. DTW distance on the same time-resampled features (pressure standardised per signature, values clipped at ±2 standard deviations), the same five enrolment signatures, the mean distance to the two nearest templates, normalised by the distances among the enrolment signatures.

### 8.3 Main results

| Test writers | Trained on | EER %, spread | EER %, earliest five | ACC %, spread | Classical DTW EER %, spread / earliest five |
|---|---|---|---|---|---|
| All five datasets, 277 writers | the other 9 folds | **2.05 ± 0.08** (2.10 ± 0.06) | **5.44 ± 0.05** (5.51 ± 0.08) | 98.2 | 6.53 / 14.29 (6.60 / 14.48) |
| – of which SVC-2004, 40 writers | same | 1.30 ± 0.13 (1.95 ± 0.07) | 4.81 ± 0.63 (5.90 ± 0.16) | 98.9 | 4.90 / 12.25 (5.00 / 12.02) |
| – of which MOBISIG, 83 writers | same | 2.68 ± 0.21 (2.85 ± 0.16) | 7.88 ± 0.26 (8.00 ± 0.24) | 97.7 | 6.16 / 14.17 (6.20 / 14.58) |
| SVC-2004, 40 writers | the other 36 SVC-2004 writers + MOBISIG | 1.49 ± 0.49 (1.85 ± 0.45) | 4.19 ± 0.09 (5.40 ± 0.53) | 98.8 | 4.90 / 12.25 (5.00 / 12.02) |
| SVC-2004, 40 writers | the other 36 SVC-2004 writers only | 1.88 ± 0.19 (2.76 ± 0.29) | 6.06 ± 0.43 (7.01 ± 0.83) | 98.7 | 4.90 / 12.25 (5.00 / 12.02) |
| Three datasets never used during development, 154 writers | SVC-2004 + MOBISIG only | 1.73 ± 0.15 | 2.90 ± 0.06 | 98.4 | 7.25 / 13.21 |

The last row uses five seeds, the others three.

1. In every row and for both enrolment choices the error rate is well below classical DTW (22–58 % of the DTW error rate), even when only 36 writers are used for training.
2. The 154 writers that were never looked at while designing or tuning the model reach 1.73 %, so the model is not merely fitted to the development data.
3. With the earliest five signatures as enrolment, the overall error rate is 2.7 times higher than with spread enrolment. Five signatures written in one sitting are very similar to each other and do not show how the writer normally varies. This is the main weakness of the model at present.

![Score distributions of genuine and forged signatures for both enrolment choices](figures/score_distributions.png)

![Error trade-off (DET) curves of classical DTW, of each branch alone and of the dual-branch model](figures/det_curves.png)

Score distributions and error trade-off curves for one seed (42) and all 277 writers. In each fold the threshold is the equal-error threshold of the *other nine* folds, so it is never fitted on the test writers; the scores of the ten folds are then pooled. This is why the numbers in these two figures differ slightly from the three-seed means in the table.

### 8.4 Other architectures under the same protocol

SVC-2004, 40 test writers, spread enrolment, single model. Every trainable model is trained on the other 36 SVC-2004 writers plus MOBISIG. The first seven models use exactly the same preprocessing as the DTW baseline, compress the whole signature into one vector and compare vector distances.

| Model | Parameters | Multiply–adds | EER % | ACC % |
|---|---|---|---|---|
| Unidirectional GRU | 71,808 | 13.9 M | 21.06 ± 1.23 | 81.5 |
| Unidirectional LSTM | 89,600 | 18.5 M | 20.94 ± 1.06 | 81.7 |
| Bidirectional LSTM | 56,832 | 10.1 M | 19.28 ± 0.53 | 83.2 |
| CNN + unidirectional LSTM + attention (our earlier model) | 132,737 | 8.2 M | 9.76 ± 0.09 | 91.5 |
| CNN only | 50,816 | 2.9 M | 9.33 ± 1.94 | 92.2 |
| TCN | 84,992 | 19.1 M | 7.56 ± 0.61 | 93.7 |
| Small Transformer | 80,384 | 5.3 M | 7.25 ± 0.08 | 93.9 |
| Classical DTW (folds of the seven models / folds of the dual-branch model) | – | – | 5.21 / 4.90 | 96.2 / 96.6 |
| **Dual-branch model** | **66,312** | **12.2 M** | **1.49 ± 0.49** | **98.8** |

![Equal error rate and accuracy of the nine methods on SVC-2004](figures/model_comparison.png)

All seven embedding models lose to classical DTW, so changing the type of network is not enough. We believe the comparison method is what matters: once a signature is compressed into a single vector, *which part differs* can no longer be seen. The dual-branch model keeps a part-by-part comparison and lets the network learn which differences indicate another writer. The ablation below, where removing the alignment doubles the error rate, is consistent with this explanation.

The seven models and the dual-branch model use different fold splits, which is why DTW has two numbers; that gap is far smaller than the gaps between models.

### 8.5 Component ablation

One component is removed at a time and the model is retrained from scratch. Five datasets, 277 writers, 10 folds, 3 seeds. Δ = ablated − full, so a positive value means worse. ★ = the 95 % interval excludes zero (bootstrap over writers, 1,000 resamples).

| Removed component | EER %, spread | Δ | EER %, earliest five | Δ | Δ within its own branch, spread / earliest five |
|---|---|---|---|---|---|
| None (full model) | 2.05 ± 0.08 | – | 5.44 ± 0.05 | – | – |
| Alignment attention | 4.07 ± 0.10 | +2.03 ★ | 8.01 ± 0.16 | +2.57 ★ | +4.12 / +4.83 |
| Local personalisation | 2.56 ± 0.08 | +0.51 ★ | 6.04 ± 0.15 | +0.60 ★ | +0.98 / +0.91 |
| Unidirectional LSTM | 2.30 ± 0.08 | +0.25 ★ | 6.11 ± 0.25 | +0.67 ★ | +0.40 / +1.23 |
| Enrolment calibration (fixed formula instead) | 2.22 ± 0.17 | +0.17 | 5.77 ± 0.15 | +0.33 | +0.42 / +0.21 |
| Attention pooling (mean instead) | 2.25 ± 0.05 | +0.20 ★ | 5.40 ± 0.09 | −0.04 | +0.17 / +0.31 |
| Personal habit solution | 2.14 ± 0.09 | +0.09 | 5.68 ± 0.10 | +0.24 | +2.58 / +3.27 |
| Copier comparison | 2.19 ± 0.18 | +0.14 ★ | 5.65 ± 0.06 | +0.21 ★ | +1.29 / +1.76 |
| Global quantities | 2.23 ± 0.09 | +0.18 | 5.52 ± 0.07 | +0.08 | +0.93 / +1.39 |
| Shape deviation | 2.05 ± 0.05 | 0.00 | 5.45 ± 0.02 | +0.01 | −0.04 / −0.03 |
| Whole habit branch | 2.64 ± 0.09 | +0.59 ★ | 6.46 ± 0.19 | +1.02 ★ | – |
| Whole alignment branch | 4.29 ± 0.25 | +2.24 ★ | 7.64 ± 0.21 | +2.20 ★ | – |
| Control: average of two alignment branches | 2.45 ± 0.08 | +0.41 ★ | 6.15 ± 0.07 | +0.72 ★ | – |

![Increase of the equal error rate when one component or one kind of input is removed](figures/ablation.png)

The figure shows the Δ columns of this table and of the table in 8.6. Left: in the fused model, with 95 % intervals. Right: within the branch the component belongs to; for the inputs, within each branch separately.

- **The alignment attention matters most.** Comparing step by step without aligning first doubles the error rate.
- **The two branches look at different things.** Replacing the habit branch by a second alignment branch is still worse than the dual-branch model, so the gain is not just the effect of averaging two models.
- **The three habit-branch components matter a lot inside their branch and little after fusion** (0.1–0.2, within noise), because the alignment branch covers most of the same cases. Both numbers are listed.
- **The shape deviation has no effect** and could be removed.

### 8.6 Input ablation

One kind of information is removed at a time, from both branches together. Direction and curvature are removed from the alignment branch only, because direction *is* the shape input of the habit branch. Same setting and notation as in 8.5.

| Removed information | EER %, spread | Δ | EER %, earliest five | Δ | ACC %, spread |
|---|---|---|---|---|---|
| None (full input) | 2.05 ± 0.08 | – | 5.44 ± 0.05 | – | 98.2 |
| Pressure | 2.85 ± 0.12 | +0.80 ★ | 6.91 ± 0.08 | +1.47 ★ | 97.5 |
| Speed and rhythm | 2.30 ± 0.11 | +0.25 | 6.78 ± 0.21 | +1.34 ★ | 97.9 |
| Direction and curvature | 2.02 ± 0.05 | −0.03 | 5.67 ± 0.22 | +0.23 | 98.2 |
| Coordinates and ink length | 2.13 ± 0.11 | +0.08 | 5.57 ± 0.17 | +0.13 | 98.1 |

Pressure is the single most useful kind of information: removing it clearly hurts under both enrolment choices. Removing direction or coordinates changes almost nothing, presumably because the remaining channels still carry similar information.

### 8.7 Held-out datasets

A whole dataset is kept out of training: the model is trained on the other four and tested on this one, with one threshold shared by all test writers.

| Test dataset | Dual-branch EER %, spread / earliest five | ACC % | Classical DTW EER %, spread / earliest five |
|---|---|---|---|
| SVC-2004 | **2.42 ± 0.35** / 5.31 ± 0.09 | 97.7 | 5.21 / 12.02 |
| MOBISIG | **3.67 ± 0.29** / 8.31 ± 0.27 | 96.7 | 6.22 / 14.59 |
| SigComp2011 Dutch | **1.74 ± 0.11** / 2.91 ± 0.09 | 98.4 | 10.45 / 14.61 |
| SigComp2011 Chinese | **1.37 ± 0.27** / 2.01 ± 0.44 | 98.7 | 5.85 / 16.23 |
| SignEEG | **0.85 ± 0.11** / 1.35 ± 0.11 | 99.3 | 5.08 / 9.69 |

![Equal error rate on each dataset when it is held out of training, compared with classical DTW](figures/held_out_datasets.png)

The model is more accurate than DTW on all five. The Dutch and Chinese sets were recorded with the same tablet model, so they do not count as new devices for each other.

### 8.8 Limitations

- **Enrolment in one sitting.** With the earliest five signatures as enrolment, the EER is 5.44 % instead of 2.05 %.
- **Capture hardware.** All results come from the five public datasets above. Behaviour on other capture hardware has not been measured here.
- **Feature scale.** The cross-validation numbers standardise the 13 features with statistics of the training writers of the same dataset. The reference implementation uses the user's own five enrolment signatures instead. Measured with the same trained weights (earliest-five enrolment, 277 writers, 3 seeds), the EER is 5.44 ± 0.05 % with the former and 5.50 ± 0.16 % with the latter, a difference within noise. Per dataset the differences go in both directions, between −0.49 and +0.44 percentage points.
- **Two separately trained branches.** The fusion weight is a single number chosen on one development dataset.
- **Dynamics are not hidden from forgers.** In SVC-2004 the forgers could replay the writing process of the genuine signature. The dynamics are harder to imitate than the shape, but they are not invisible.

## 9. Reference implementation

`core/sig_dual.py` is a single-file implementation of feature extraction, enrolment and scoring. It needs only NumPy. Feature extraction runs in float64 and the model in float32. It follows the description above step by step.

```python
import sig_dual as D

model = D.Model("deploy_dual.npz")                 # weights, see the table below

# One signature = [[x, y, stroke_start, pressure, time_ms], ...]
templates = [D.prepare(points) for points in five_enrolment_signatures]
scale = D.user_scale(templates)                    # the user's own feature scale, kept fixed afterwards

score, s_align, s_habit = model.score(templates, D.prepare(query_points), scale)
# larger score = more likely forged
```

Notes:

- Strokes with fewer than two points are dropped (a single tap is not part of a signature).
- Pressure is expected as a raw 12-bit reading (0–4095). Only its relative variation within a signature matters, apart from a very small constant in the global quantities.
- When the pen retraces its path exactly (a turn of 180°), the turning angle takes the sign of the raw angle difference instead of depending on floating-point rounding. Different platforms therefore produce the same features.

### Weight file

The weights are stored in a NumPy `.npz` archive. The trained weight file is not included in this repository. A convolution with kernel *k* from *c* input channels to *f* filters is stored as a (k·c, f) matrix; `_b` is the bias.

| Array | Shape | Role |
|---|---|---|
| `align/phi` | (91, 24) | comparison features, kernel 7 over 13 channels, no bias |
| `align/sharp`, `align/window` | scalars | log α and log *w* of the alignment attention |
| `align/c1`, `align/c2` (+ `_b`) | (144, 24), (72, 24) | two convolutions, kernel 3 |
| `align/lstm`, `align/lstm_u`, `align/lstm_b` | (24, 96), (24, 96), (96,) | LSTM input weights, recurrent weights and bias; gate order i, f, g, o |
| `align/att`, `align/ev` (+ `_b`) | (24, 8), (24, 8) | attention pooling and evidence heads |
| `align/out`, `align/bias` | (24,), scalar | enrolment calibration weights u, v, w and b |
| `habit/s1` … `habit/s4` (+ `_b`) | (21, 32), 3 × (160, 32) | shape trunk |
| `habit/d1`, `habit/d2` (+ `_b`) | (20, 24), (120, 12) | dynamics encoder |
| `habit/c1`, `habit/c2` (+ `_b`) | (15, 16), (80, 6) | shape code |
| `habit/pop`, `habit/copy` | (97, 12) each | average-writer and copier weights |
| `habit/lam` | (3,) | log shrinkage strengths: constant term, shape features, position code |
| `habit/noise_own`, `habit/noise_copy`, `habit/noise_shape` | (12,), (12,), (6,) | log noise floors |
| `habit/mix_ridge` | (1,) | regulariser of the copier-to-writer position estimate |
| `habit/r1`, `habit/r2` (+ `_b`) | (260, 48), (240, 48) | read-out convolutions, kernel 5 |
| `habit/h1`, `habit/h2` (+ `_b`) | (130, 64), (64, 1) | output layers |
| `weight_align`, `weight_habit` | scalars | 1/κ<sub>A</sub> and 0.6/κ<sub>H</sub> of the final score |

The trainable arrays add up to 12,547 (alignment) and 53,765 (habit) parameters.

## 10. Training code

`core/sigver.py` is the TensorFlow code behind the results of section 8: feature extraction, the two branches, the training loop and the cross-validation. The branches are written with plain `tf.Variable` and `tf.einsum` instead of Keras layers, because every weight carries a leading *model* axis. The ten folds of a cross-validation are ten models that are trained as one computation, compiled with XLA.

| Where in `core/sigver.py` | Contents |
|---|---|
| Section 1 | time-resampled view (`feature_from_xyp`); commands `build-svc`, `build-mobisig` |
| Section 3.1 | arc-length view (`arc_feature`, `global_feature`), the perturbed copies used for augmentation (`jitter_strokes`); command `build-strokes` |
| Sections 3.3 and 3.4 | `AlignBranch` and `HabitBranch`: forward pass, loss, sampling of one training step, learning-rate schedule |
| Section 3.5 | `train_branch` (AdamW), the enrolment choices, scoring, folds and score fusion; commands `cv-dual`, `train-dual` |

It was run with Python 3.12, TensorFlow 2.21, NumPy 2.4, SciPy 1.17 and scikit-learn 1.9 on one GPU with 16 GB of memory. All commands are run from the repository root; `python core/sigver.py <command> -h` lists the options of a command.

### 10.1 Preparing the data

The datasets have to be obtained from their providers: SVC-2004 (Task 2), MOBISIG, the online part of SigComp2011 (ICDAR 2011 Signature Verification Competition) and SignEEG v1.0 (Zenodo record 8332198). The writer and the genuine/forged label are read from the file names and folder names, so the original names must be kept:

| Dataset | Files expected below `--src` |
|---|---|
| SVC-2004 Task 2 | `U1S1.TXT` … `U40S40.TXT` |
| MOBISIG | `USER1/SIGN_GEN_*.csv`, `USER1/SIGN_FOR_*.csv`, … |
| SigComp2011 | the `.HWR` files of the online training set and test set, in their original `Dutch` and `Chinese` folders |
| SignEEG | `<writer id>/Genuine/*.csv` and `<writer id>/Forged/*.csv` |

Each dataset becomes one folder under `derived/`. The folder names are fixed (`DUAL_SETS` in `core/sigver.py`).

```bash
export PYTHONPATH=core
G="python core/lab/build_online_generic.py --kin --presnorm --xy_center_scale"

# time-resampled view: 13 features x 256 steps (section 2.2)
python core/sigver.py build-svc     --kin --presnorm --src data/svc2004_task2 --out derived/data_task2_256_kin_presnorm
python core/sigver.py build-mobisig --kin --presnorm --src data/mobisig       --out derived/data_mobisig_256_kin_presnorm
$G --dataset sigcomp11 --src data/sigcomp2011 --out derived/data_sc11nl_256_kin_presnorm_xyc
$G --dataset sigcomp11 --src data/sigcomp2011 --out derived/data_sc11cn_256_kin_presnorm_xyc --file_glob "**/Chinese/**/*.HWR" --uid_base 152
$G --dataset signeeg   --src data/signeeg     --out derived/data_signeeg_256_kin_presnorm_xyc

# raw strokes for the arc-length view (section 2.3): adds strokes.npz to each folder
python core/sigver.py build-strokes --dataset svc --src data/svc2004_task2
python core/sigver.py build-strokes --dataset mob --src data/mobisig
$G --dataset sigcomp11 --src data/sigcomp2011 --out derived/data_sc11nl_256_kin_presnorm_xyc --strokes
$G --dataset sigcomp11 --src data/sigcomp2011 --out derived/data_sc11cn_256_kin_presnorm_xyc --file_glob "**/Chinese/**/*.HWR" --uid_base 152 --strokes
$G --dataset signeeg   --src data/signeeg     --out derived/data_signeeg_256_kin_presnorm_xyc --strokes
```

`--kin` adds features 9–13, `--presnorm` standardises the pressure within each signature, and `--xy_center_scale` scales X and Y after centring each signature (SigComp2011 stores whole-page coordinates, so the usual scale would leave the shape itself very small).

### 10.2 Cross-validation

```bash
# all five datasets, 277 writers, 10 folds (section 8.3); repeat with --seed 1 and --seed 2
python core/sigver.py cv-dual --sets svc,mob,nl,cn,eeg --test svc,mob,nl,cn,eeg --seed 42 --parallel 10 --out outputs/cv_all_seed42.csv

# SVC-2004 only as test set, MOBISIG added to every training fold (section 8.4)
python core/sigver.py cv-dual --sets svc,mob --test svc --seed 42 --parallel 10 --out outputs/cv_svc_seed42.csv

# one dataset held out of training completely (section 8.7)
python core/sigver.py cv-dual --sets svc,mob,nl,cn,eeg --test mob --folds 1 --seed 42 --out outputs/cv_heldout_mob_seed42.csv

# component ablation (section 8.5): retrain one branch without a component, take the other branch from the full run
python core/sigver.py cv-dual --sets svc,mob,nl,cn,eeg --test svc,mob,nl,cn,eeg --seed 42 --parallel 10 \
    --branches align --off attn --with outputs/cv_all_seed42.npz --out outputs/cv_all_attn_seed42.csv

# input ablation (section 8.6): retrain both branches without one kind of input
python core/sigver.py cv-dual --sets svc,mob,nl,cn,eeg --test svc,mob,nl,cn,eeg --seed 42 --parallel 10 --off prs --out outputs/cv_all_prs_seed42.csv
```

On that GPU the first command trains both branches for all ten folds in about seven to nine minutes and uses about 10 GB of GPU memory; a smaller `--parallel` needs less memory and more time. Our runs set `XLA_FLAGS=--xla_gpu_autotune_level=0` and `TF_FORCE_GPU_ALLOW_GROWTH=true`. The command prints one line per branch and dataset, and writes the same numbers to the CSV file:

```
  dual  all spread EER  1.95, ACC 98.3 | 4 random draws  2.77 | earliest five  5.48
```

This is the line of seed 42 in our run (the table in section 8.3 gives the mean of three seeds). A rerun gives numbers close to these, not identical ones: on a GPU the training of the alignment branch is not bit-reproducible, even with the same seed. *spread* and *earliest five* are the two enrolment choices of section 8.2; the four random draws are an additional check. The scores of every signature are saved next to the CSV file as `.npz`, so other metrics can be computed without retraining. The names accepted by `--off` are listed in the docstrings of `AlignBranch` and `HabitBranch`.

### 10.3 Training the model for deployment

```bash
python core/sigver.py train-dual --cv outputs/cv_all_seed42.npz --out outputs/model/deploy_dual.npz
```

This trains one model on all writers except the SigComp2011 Chinese author discussed in section 8.1 (`--skip`). The scales κ<sub>A</sub> and κ<sub>H</sub> of the final score come from the out-of-fold scores of the cross-validation given by `--cv`. The result is the weight file of section 9 and can be loaded with `sig_dual.Model`. Besides the arrays listed there it contains `sets` and `scale` (the per-dataset feature statistics used during training, which the reference implementation replaces by the user's own) and `th_far0.05`, `th_far0.01`, `th_far0.001`: the scores below which 5 %, 1 % and 0.1 % of the out-of-fold skilled forgeries were accepted, with earliest-five enrolment.
