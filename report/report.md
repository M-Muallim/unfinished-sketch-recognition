---
title: "Recognizing Unfinished Sketches"
subtitle: "Deep Learning Course Project Report"
author: "M. Muallim"
date: "December 2026"
---

# 1. Introduction

People can usually tell what someone is drawing long before the drawing is finished. This project asks whether neural networks can do the same, and what helps them do it. We study two questions:

1. **Does training on partial sketches help a model recognise objects earlier?** We compare models trained on finished drawings only with models trained on a mix of 25%, 50%, 75% and 100% complete drawings.
2. **Does the order of pen strokes carry useful information?** We compare a convolutional neural network (CNN), which sees only the picture, with a gated recurrent unit (GRU) network, which reads the pen movements in order, and we test the GRU on drawings whose strokes have been shuffled.

Earlier work on sketch recognition with recurrent networks [[2]](#ref2) motivates the sequence model. Our hypotheses were that partial-sketch training improves early recognition, and that shuffling the strokes reduces the GRU's accuracy.

# 2. Data

**Source.** We use Google's Quick, Draw! dataset [[1]](#ref1), in its *simplified* form: each drawing is a list of strokes, each stroke a list of (x, y) points, scaled to a 0–255 box and simplified with the Ramer–Douglas–Peucker algorithm. Stroke order and point order are preserved.

**Sampling.** We chose 10 everyday categories: apple, banana, bicycle, car, cat, clock, fish, house, tree and umbrella. From each, we kept only drawings that the game's own classifier recognised (to reduce label noise) and sampled 2,000 at random with a fixed seed, for 20,000 drawings in total.

**Splits.** Original drawings were split 70/15/15 into training (14,000), validation (3,000) and test (3,000) sets, stratified by category. All partial versions of a drawing are generated after splitting and stay in their drawing's split, so no drawing appears in more than one split.

**Partial sketches.** At completion stage *p* ∈ {25%, 50%, 75%, 100%} we keep the first ⌈p · n⌉ strokes of an *n*-stroke drawing, with a minimum of one. Drawings have 4.6 strokes on average (median 4); 11% have only one stroke, so for them all stages are identical.

**Visible-only preprocessing.** The simplified coordinates were scaled using the finished drawing, so a partial drawing's raw coordinates reveal where the missing strokes will be. We therefore re-normalise every partial drawing using only its visible points: we compute the bounding box of the visible points, scale its longer side to 1 while keeping the aspect ratio, and centre it.

**CNN input.** The visible strokes are drawn as white lines on a black canvas at 192 × 192 pixels and downsampled to 48 × 48 with a Lanczos filter (anti-aliasing), giving a grayscale image with values in [0, 1].

**GRU input.** Each point becomes a vector of six numbers: the offset (dx, dy) from the previous point of the same stroke; an absolute position anchor (ax, ay) that is non-zero only on the first point of each stroke; a start-of-stroke flag; and an end-of-stroke flag. The anchor preserves the spatial layout, so shuffling the strokes changes their order but not the picture. Sequences have 42 points on average (maximum 150).

# 3. Models

**CNN.** A small convolutional network [[4]](#ref4). Three convolutional blocks, each a 3 × 3 convolution (32, 64 and 128 filters), batch normalisation [[5]](#ref5), ReLU and 2 × 2 max pooling, reduce the 48 × 48 input to 128 × 6 × 6 feature maps. A classifier with dropout (0.3), a 256-unit hidden layer and a 10-way output follows. The network has 1.28 million parameters.

**GRU.** Each input point is embedded by a linear layer (6 → 64) with ReLU and read by a two-layer unidirectional GRU [[3]](#ref3) with 192 hidden units (dropout 0.2 between layers). The top layer's hidden state after the last real point is passed through dropout (0.3) and a linear layer to 10 outputs. Variable-length sequences are padded and packed, so padding never affects the output. The network has 0.37 million parameters.

# 4. Experimental setup

**Training conditions.** In the *complete* condition every training example is a finished drawing. In the *partial* condition, each time a training drawing is used one of its four versions (25/50/75/100%) is chosen uniformly at random.

**Matched budget.** Each epoch uses every training drawing exactly once, so both conditions of an architecture take the same number of gradient steps: 20 epochs for the CNN and 25 for the GRU, with batch size 128.

**Optimisation.** Both models minimise cross-entropy loss with Adam [[6]](#ref6), a one-cycle learning-rate schedule [[7]](#ref7) (peak 10⁻³ for the CNN, 2 × 10⁻³ for the GRU) and gradient-norm clipping at 1.0, implemented in PyTorch [[8]](#ref8).

**Model selection.** After every epoch we measure validation accuracy at all four stages and keep the checkpoint with the highest mean of the four.

**Runs.** Two architectures × two training conditions × three random seeds (0, 1, 2) give 12 runs. The seed controls weight initialisation, data order and the stage sampling; the data split is the same for all runs.

**Evaluation.** All numbers below are on the held-out test set, as mean ± standard deviation over the three seeds.

* *Top-1 accuracy* at each completion stage.
* *Stable by halfway:* we query the model after every stroke. A sketch counts as a success if its top guess is correct by stroke ⌈n/2⌉ and stays correct after every later stroke, up to the last one. Sketches that never reach a stable correct guess count as failures.
* *Stroke-order probe:* at each stage we randomly permute the visible strokes (each stroke keeps its points, point order and position) and compare the GRU's accuracy with the original order. We average over three random permutations. The CNN serves as a control: its rendered image does not change when strokes are reordered.

# 5. Results

## 5.1 Early recognition

| Configuration | 25% | 50% | 75% | 100% | Mean |
|------------------------------|--------------|--------------|--------------|--------------|--------|
| CNN, complete only | 61.2 ± 0.1 | 80.1 ± 0.4 | 95.9 ± 0.1 | **97.6 ± 0.1** | 83.7 |
| CNN, partial training | 81.3 ± 0.3 | **92.6 ± 0.1** | **97.0 ± 0.1** | 97.2 ± 0.2 | 92.0 |
| GRU, complete only | 56.2 ± 0.9 | 76.4 ± 0.3 | 94.8 ± 0.1 | 97.5 ± 0.2 | 81.2 |
| GRU, partial training | **83.9 ± 0.1** | 92.1 ± 0.1 | 96.5 ± 0.1 | 97.0 ± 0.2 | **92.4** |

: Table 1. Test top-1 accuracy (%) at each completion stage, mean ± standard deviation over three seeds (3,000 test drawings).

![Figure 1. Test accuracy by completion stage. Dashed lines: trained on complete drawings only; solid lines: partial-sketch training. Error bars show the standard deviation over three seeds.](../results/accuracy_curves.png){width=85%}

Partial-sketch training has a large effect on early stages (Table 1, Figure 1). At 25% of the strokes, accuracy rises from 61.2% to 81.3% for the CNN (+20.1 points) and from 56.2% to 83.9% for the GRU (+27.7 points). At 50% the gains are +12.5 and +15.7 points. On finished drawings, partial training costs about half a point (97.6% → 97.2% for the CNN, 97.5% → 97.0% for the GRU). Standard deviations over seeds are below one point, so all of these differences except the small 100% cost are far larger than run-to-run noise.

Trained on complete drawings, the CNN is better than the GRU at early stages. With partial training the order reverses at 25%: the GRU becomes the best early recogniser (83.9% vs 81.3%), while the two are within half a point from 50% on.

## 5.2 Stable recognition by halfway

| Configuration | Stable by halfway (%) |
|---|---|
| CNN, complete only | 78.4 ± 0.4 |
| CNN, partial training | 90.4 ± 0.2 |
| GRU, complete only | 75.4 ± 0.2 |
| GRU, partial training | **90.8 ± 0.1** |

: Table 2. Share of test sketches whose top guess is correct by stroke ⌈n/2⌉ and stays correct after every later stroke.

Partial training raises the share of sketches that are recognised by halfway and never lose the right answer afterwards by 12.0 points for the CNN and 15.4 points for the GRU (Table 2). With partial training, about nine in ten sketches settle on the correct class by halfway.

## 5.3 Stroke order

| GRU training | Order | 25% | 50% | 75% | 100% |
|----------------|----------|--------------|--------------|--------------|--------------|
| Complete only | original | 56.2 ± 0.9 | 76.4 ± 0.3 | 94.8 ± 0.1 | 97.5 ± 0.2 |
| Complete only | shuffled | 52.0 ± 0.9 | 67.3 ± 0.9 | 85.5 ± 0.7 | 89.1 ± 0.6 |
| Partial | original | 83.9 ± 0.1 | 92.1 ± 0.1 | 96.5 ± 0.1 | 97.0 ± 0.2 |
| Partial | shuffled | 81.0 ± 0.2 | 87.3 ± 0.2 | 91.4 ± 0.2 | 92.2 ± 0.3 |

: Table 3. GRU test accuracy (%) with the original and with randomly shuffled stroke order.

![Figure 2. GRU test accuracy with original (coloured) and shuffled (grey) stroke order.](../results/stroke_shuffle.png){width=100%}

Shuffling the visible strokes lowers GRU accuracy at every stage (Table 3, Figure 2). For the complete-only GRU the drop is 4.2, 9.2, 9.3 and 8.4 points at 25/50/75/100%; for the partial-trained GRU it is 2.9, 4.8, 5.1 and 4.8 points. The drop is smallest at 25% because only 37% of test sketches have two or more visible strokes at that stage, and shuffling cannot change a one-stroke sketch. Restricted to sketches with at least two visible strokes, the complete-only GRU drops from 50.3% to 38.9% at 25% and from 97.6% to 88.1% at 100%. The CNN's input image is identical under shuffling, so its accuracy does not change.

![Figure 3. Confusion matrices of the partial-trained CNN (seed 0) at 25% and 100% of strokes (row-normalised, %).](../results/confusion_cnn.png){width=100%}

Figure 3 shows where early mistakes come from. At 25% the largest confusions are apple → clock (16%), bicycle → clock (13%), umbrella → tree (13%) and house → tree (9%): a lone circle or a lone line is genuinely ambiguous. By 100% every class is above 95%.

# 6. Discussion

**Hypothesis 1 is supported.** Models trained only on finished drawings have never seen a sketch with missing parts, so early sketches are out of distribution for them. Mixing in partial versions teaches the model what early sketches of each class look like, at almost no cost on finished drawings, even though finished drawings are only a quarter of the partial condition's training examples.

**Hypothesis 2 is supported.** Because each stroke carries its own position anchor, a shuffled drawing describes exactly the same picture, so the drop in accuracy comes from the order alone. People tend to draw objects in typical orders (for example the outline before the details), and the GRU uses this. Interestingly, partial training roughly halves the GRU's sensitivity to order. A plausible explanation is that seeing many truncated sequences makes the GRU rely more on the shape of individual strokes and less on where they come in the sequence.

**Architecture comparison.** The CNN cannot use order but has a strong inductive bias for shapes, and leads when training ignores partial sketches. With partial training the GRU slightly overtakes it at 25%. On finished drawings the two are equal within seed noise.

**Limitations.** (1) We use 10 fairly distinct categories and only drawings the game recognised, which makes the task easier than the full dataset. (2) Completion is defined by stroke count, so the four stages of short drawings overlap, and 11% of drawings are identical at every stage. (3) Each architecture was tested at one size without hyperparameter tuning; the GRU and CNN also differ in parameter count (0.37 M vs 1.28 M), so the architecture comparison is indicative rather than controlled. (4) Three seeds give a rough estimate of variance, and the data split was fixed across seeds.

# 7. Conclusion

Training on partial sketches is a simple change that makes both a CNN and a GRU recognise drawings much earlier: at a quarter of the strokes, accuracy rises by 20 to 28 points, and nine in ten sketches are recognised by halfway and stay recognised, while accuracy on finished drawings changes by about half a point. Stroke order carries information that a sequence model uses: shuffling the strokes costs the GRU up to 9 points. Natural next steps are more categories, combining the CNN and GRU, and weighting early stages more heavily during training.

The code, trained checkpoints and a live drawing demo that updates its top three guesses after each stroke are available at <https://github.com/M-Muallim/unfinished-sketch-recognition>.

# References

[]{#ref1}\[1\] Google Creative Lab. *The Quick, Draw! Dataset.* GitHub, CC BY 4.0. <https://github.com/googlecreativelab/quickdraw-dataset>

[]{#ref2}\[2\] D. Ha and D. Eck. A Neural Representation of Sketch Drawings. *ICLR*, 2018. arXiv:1704.03477. <https://arxiv.org/abs/1704.03477>

[]{#ref3}\[3\] K. Cho, B. van Merriënboer, C. Gulcehre, D. Bahdanau, F. Bougares, H. Schwenk and Y. Bengio. Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *EMNLP*, 2014. arXiv:1406.1078. <https://arxiv.org/abs/1406.1078>

[]{#ref4}\[4\] Y. LeCun, L. Bottou, Y. Bengio and P. Haffner. Gradient-Based Learning Applied to Document Recognition. *Proceedings of the IEEE*, 86(11), 1998. doi:10.1109/5.726791. <https://doi.org/10.1109/5.726791>

[]{#ref5}\[5\] S. Ioffe and C. Szegedy. Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift. *ICML*, 2015. arXiv:1502.03167. <https://arxiv.org/abs/1502.03167>

[]{#ref6}\[6\] D. P. Kingma and J. Ba. Adam: A Method for Stochastic Optimization. *ICLR*, 2015. arXiv:1412.6980. <https://arxiv.org/abs/1412.6980>

[]{#ref7}\[7\] L. N. Smith and N. Topin. Super-Convergence: Very Fast Training of Neural Networks Using Large Learning Rates. arXiv:1708.07120, 2017. <https://arxiv.org/abs/1708.07120>

[]{#ref8}\[8\] A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS*, 2019. arXiv:1912.01703. <https://arxiv.org/abs/1912.01703>
