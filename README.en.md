[简体中文](https://github.com/chengshu228/Earthquake_LSTM/blob/main/README.md)　|　[**English**](https://github.com/chengshu228/Earthquake_LSTM/blob/main/README.en.md)

# Earthquake catalogues and retrospective LSTM evaluation

How do spatial partitions and time windows affect a sequence model? Start with the **Southern California workflow**, then compare the scripts for Japan and the Sichuan–Yunnan region.

[Southern California](California_V2/) · [Catalogue format](readme_catalog.md) · [Study and results](https://chengshu228.github.io/en/papers/california/)

## Follow the Southern California experiment

| Stage | Implementation | What to check |
| --- | --- | --- |
| Prepare events | [Merge](California_V2/merge_catalog.py) · [Filter](California_V2/filter_catalog_California.py) | Geographic boundaries, date range and minimum magnitude |
| Build features | [One region](California_V2/generate_seismic_factor1.py) · [Six regions](California_V2/generate_seismic_factor6.py) | How the 17 candidate factors change under each partition |
| Train and compare | [Model](California_V2/ANN.py) · [Folds](California_V2/lstm-fold.py) · [Chronological split](California_V2/lstm-split.py) · [Weighting](California_V2/lstm-split-weight.py) | Input windows, training cut-off and event weights |
| Inspect runs | [Feature plots](California_V2/plot-seismic_factor.py) · [Loss curves](California_V2/plot-loss.py) | Changes in the features and training convergence |

See [California](California/) for the earlier implementation, [Japan](Japan/catalog.py) for catalogue preparation and [Sichuan–Yunnan](chuandian/predict_new.py) for regional experiments.

## Connect the code to the paper

The published study selected **11 spatiotemporal features** from the available candidates. It trained on events through March 2002. In the subsequent retrospective test through September 2021, model 2 achieved an **R score of 0.62** for magnitude 6 and larger events. The score applies to that historical period and evaluation rule. It cannot establish real-time forecasting ability or support emergency decisions.

Obtain the historical SCEDC data using the [catalogue notes](California_V2/README.md). Check [config.py](California_V2/config.py) for paths and dates, and verify that training precedes the evaluation window. The full catalogue is external.

## Citation

Wang, Y., Zhang, H., Shi, Y., & **Cheng, S.** (2025). Medium-term prediction of earthquakes in Southern California using LSTM neural network. Journal of University of Chinese Academy of Sciences, 42(2), 199–208. [DOI 10.7523/j.ucas.2023.068](https://doi.org/10.7523/j.ucas.2023.068) · [Research summary](https://chengshu228.github.io/en/papers/california/)

Related studies · [Sichuan–Yunnan](https://chengshu228.github.io/en/papers/sichuan/) · [Wenchuan](https://chengshu228.github.io/en/papers/wenchuan/)
