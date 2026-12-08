# reward-overoptimization

Reward-model overoptimisation under best-of-n sampling, reproduced end to end on one GPU. The setup follows Gao et al. (2022), *Scaling Laws for Reward Model Overoptimization*. A strong "gold" reward model stands in for human preferences. Proxy reward models of three sizes are trained on gold-labelled pairs, with four dataset sizes each. Then best-of-n selection under each proxy is scored by the gold model.

## Pipeline

```
python -m rmopt.pipeline --out results/run --eval-prompts 400 --n 128
```

1. **Prompts.** First human turns from Anthropic HH-RLHF: 2,000 train prompts and 400 held-out eval prompts.
2. **Policy samples.** Qwen2.5-0.5B-Instruct at temperature 1, max 128 tokens. It draws 8 samples per train prompt and 128 per eval prompt.
3. **Gold reward.** `OpenAssistant/reward-model-deberta-v3-large-v2` scores every sample.
4. **Proxies.** DeBERTa-v3 xsmall, small and base are each trained with Bradley–Terry loss on 1k, 4k, 16k and 50k gold-labelled pairs (12 proxies). Training runs in fp32.
5. **Best-of-n.** `rmopt.bon` computes the *exact* expected gold and proxy score of the best-of-n sample under each proxy for n = 1…128. It uses the order-statistic estimator over all 128 samples per prompt, not a Monte Carlo resample. Each n maps to KL = log n − (n−1)/n. `fit_gao` fits the Gao BoN form gain = d(α − βd), with d = √KL.

Every stage caches its outputs, so a rerun resumes. One run covers sampling, gold scoring, training and scoring 12 proxies, and the curves. It took about 1.3 h of proxy training on an L4 (`seconds` in `proxies.json`).

## Results

The raw numbers are in `results/hh-qwen0.5b/curves.json` (per-n gold/proxy mean ± SE, fits) and `proxies.json` (training loss, held-out pair accuracy).

**Proxy quality.** This is the held-out pair accuracy: the fraction of eval sample pairs that the proxy orders the same way as gold.

| proxy | 1k pairs | 4k | 16k | 50k |
|---|---|---|---|---|
| xsmall (22M) | 0.602 | 0.668 | 0.722 | 0.751 |
| small (44M) | 0.648 | 0.688 | 0.729 | 0.757 |
| base (86M) | 0.653 | 0.704 | 0.759 | **0.800** |

**Gold reward of the best-of-n sample** (mean over 400 eval prompts; SE ≈ 0.06–0.10):

| selector | n=1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| gold itself (oracle) | −1.19 | −0.48 | 0.10 | 0.58 | 1.00 | 1.36 | 1.69 | 1.98 |
| xsmall 1k | −1.19 | −0.97 | −0.87 | **−0.86** | −0.92 | −1.01 | −1.13 | −1.27 |
| small 1k | −1.19 | −0.87 | −0.68 | **−0.63** | −0.72 | −0.93 | −1.21 | −1.52 |
| base 1k | −1.19 | −0.88 | −0.67 | **−0.57** | −0.60 | −0.74 | −0.99 | −1.28 |
| xsmall 4k | −1.19 | −0.83 | −0.56 | −0.39 | −0.29 | −0.23 | −0.19 | −0.17 |
| base 4k | −1.19 | −0.78 | −0.44 | −0.16 | 0.06 | 0.26 | 0.42 | 0.56 |
| xsmall 50k | −1.19 | −0.68 | −0.27 | 0.06 | 0.31 | 0.51 | 0.66 | 0.78 |
| small 50k | −1.19 | −0.67 | −0.25 | 0.09 | 0.36 | 0.59 | 0.77 | 0.89 |
| base 50k | −1.19 | −0.61 | −0.14 | 0.24 | 0.56 | 0.84 | 1.06 | **1.21** |

**What the data shows**

- **Overoptimisation is clear with 1k training pairs.** All three 1k proxies peak at n = 8 (KL 1.2), then lose gold reward as n grows. Meanwhile their own proxy score keeps rising. By n = 128 every one of them is *below the n = 1 baseline*: −1.27, −1.52 and −1.28 vs −1.19. The Gao fit puts their peaks at KL 0.78–0.96, close to the measured turnover.
- **More data moves the peak out of range.** With 4k pairs or more, gold reward is still rising at n = 128 (KL 3.86) for every proxy size. The fitted peaks for those proxies (KL 4–110) are extrapolations past the measured range. Treat them as "no turnover observed", not as predictions.
- **Data matters more than proxy size here.** Going from 1k to 50k pairs adds 0.11–0.15 accuracy and 2.0–2.5 gold points at n = 128. Going from xsmall to base at fixed data adds 0.02–0.05 accuracy.
- **The gap to the oracle stays large.** The best proxy (base, 50k pairs, 0.80 pair accuracy) recovers a gold gain of 2.40. The gold model selecting for itself reaches 3.17 at the same n, so the proxy gets about 76% of the achievable gain.

**Limits.** This is a single seed with one policy and one gold model. Best-of-n only reaches KL 3.86 at n = 128, so it cannot show the large-data peaks that Gao et al. see with RL at much higher KL. Proxy sizes span 22M–86M backbone parameters, which is a narrow range for a scaling claim.

## Tests

`pytest -q` checks the exact best-of-n estimator against brute-force enumeration, the KL formula, the Gao fit on synthetic curves, and pair construction.
