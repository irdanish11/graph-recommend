# graph-recommend

A product recommender that treats Amazon's "customers also bought" links as a graph. A GraphSAGE network (DGL) learns product embeddings from the graph and from TF-IDF features of product titles, trained as link prediction and evaluated as retrieval with Hit Rate@500. The project also includes a depth ablation from 1 to 9 GraphSAGE layers, an aggregator comparison, and a network analysis of the reviewer–product graph.

This was my solo project for the Social Network Analysis course of my MS in Data Science (FAST-NUCES, spring 2022).

<img src="docs/pipeline.drawio.svg" alt="Pipeline: product metadata to also-bought graph with TF-IDF features, train/test edge split, GraphSAGE link prediction and Hit Rate@500; reviews to a bipartite edge list analysed with NetworkX">

## Data

The [Amazon product dataset](http://jmcauley.ucsd.edu/data/amazon/links.html) by Julian McAuley (UCSD, 2014 version), **Automotive** category:

- `meta_Automotive.json.gz` (product metadata) for the recommender;
- `reviews_Automotive_5.json.gz` (5-core reviews) for the network analysis.

Download both into `dataset/` (it is git-ignored).

## How it works

**Graph** (`utils/preprocessing.py`). Products missing any metadata field are dropped. Each product's `also_bought` list is restricted to products in the dataset, and every pair becomes a directed edge *product → also-bought product*. Node features are a TF-IDF of the product titles. After filtering the graph has 1,150 products with 2,912-dimensional features.

**Training data** (`utils/utils.py`). 10% of the edges are held out as test positives and removed from the graph used for message passing. Negative edges are sampled uniformly from product pairs that are not linked.

**Model** (`model/graphsage.py`, `train.py`). A stack of GraphSAGE (`SAGEConv`) layers with the mean aggregator and ReLU produces an embedding for each product. An edge is scored by the dot product of its two embeddings, and the model is trained with binary cross-entropy on positive versus negative edges (Adam, learning rate 0.01, 100 epochs, full graph on CPU).

**Evaluation: Hit Rate@500** (`eval.py`). For each product, the 500 products with the nearest embeddings (Euclidean distance) are retrieved. It counts as a hit if any of the product's also-bought items is among them, and the hit rate is the share of products with a hit. It is computed after every epoch.

## Results

### Depth ablation (mean aggregator, 100 epochs each)

<img src="docs/depth-ablation.svg" alt="Hit Rate@500 falls from 0.72 with one layer to 0.34 with nine, while time per epoch rises from 0.5 to 6.5 seconds">

Each deeper run adds one layer and doubles the width (16, 32, 64, … up to 4,096 units), so depth and width change together.

| SAGEConv layers | Final Hit@500 | Best Hit@500 (epoch) | Mean Hit@500 | Final loss | Seconds/epoch |
|---|---|---|---|---|---|
| 1 | **0.7165** | 0.7809 (3) | 0.6851 | 0.2257 | 0.46 |
| 2 | 0.5765 | 0.6504 (1) | 0.5732 | 0.2202 | 0.58 |
| 3 | 0.5513 | 0.6217 (1) | 0.5183 | 0.2280 | 0.58 |
| 4 | 0.4974 | 0.6843 (1) | 0.4623 | 0.2555 | 0.60 |
| 5 | 0.4600 | 0.6191 (1) | 0.4312 | 0.2582 | 0.64 |
| 6 | 0.4739 | 0.6574 (2) | 0.4315 | 0.2620 | 0.70 |
| 7 | 0.3678 | 0.6722 (9) | 0.3891 | 0.2878 | 1.18 |
| 8 | 0.3626 | 0.6713 (3) | 0.4584 | 0.4448 | 3.21 |
| 9 | 0.3417 | 0.6113 (5) | 0.3934 | 0.4272 | 6.52 |

Values come from each run's `artifacts/mean-<N>layers/history.pkl` (the run name counts the input as a layer, so `mean-2layers` has one SAGEConv layer). The terminal summaries are in `results/`, and per-run loss and hit-rate curves in `artifacts/*/plots/`.

- The single-layer model is clearly the best, and the hit rate falls almost steadily as layers are added, which fits the over-smoothing and optimisation problems known for deep GNNs.
- The deeper, wider models had loss spikes in the first few epochs at this learning rate and finished with higher loss.
- For most depths the best hit rate came in the first few epochs and then declined while the training loss kept falling. The training objective (dot-product link classification) and the evaluation (Euclidean nearest-neighbour retrieval) do not line up exactly.

### Aggregator comparison

Two SAGEConv layers (16 and 32 units), 100 epochs, values averaged over all epochs. These runs were done for the final presentation; their artefacts are not in this repository.

| Aggregator | Mean Hit@500 | Mean loss | Seconds/epoch |
|---|---|---|---|
| Mean | 0.5732 | 0.2878 | 0.58 |
| **GCN** | **0.8719** | 0.3391 | 0.57 |
| Pooling | 0.4228 | 0.5433 | 0.79 |
| LSTM | 0.3299 | 1.2898 | 28.37 |

GCN-style aggregation gave the best hit rate at the same cost as the mean aggregator; the LSTM aggregator was the worst and about 49 times slower.

### How to read Hit@500

Retrieving 500 of 1,150 products covers 43% of the catalogue (the dashed line in the plot), so Hit@500 is a lenient metric. Use it to compare the configurations here with each other, not as an absolute measure of recommendation quality.

### Network analysis

The reviewer–product bipartite graph built from the 5-core reviews, analysed with NetworkX (`analysis.py`):

| Property | Value |
|---|---|
| Reviewers | 2,927 |
| Products | 1,835 |
| Average shortest path length | 4.30 |
| Diameter | 8 |
| Average (bipartite) clustering coefficient | 0.074 |

Both degree distributions are heavy-tailed: most reviewers have 5–20 reviews, and a few products have far more reviewers than the rest.

## Running it

Requirements: Python 3.9, PyTorch and the packages in `requirements.txt` (DGL 0.6.1).

```shell
pip install torch -r requirements.txt
python utils/data_transformer.py      # reviews -> dataset/automotive_5.net
python analysis.py                    # network analysis and degree plots
python train.py                       # GraphSAGE training and Hit Rate@500
```

`train.py` sets the configuration at the bottom: `LAYERS_UNITS` (the hidden widths, one entry per SAGEConv layer) and `AGGREGATOR` (`mean`, `gcn`, `pool` or `lstm`). Each run writes `history.pkl`, `model.pth` and loss and hit-rate plots to `artifacts/<aggregator>-<N>layers/`.

## Credits

- The edge split, negative sampling, dot-product predictor and loss follow the DGL link prediction tutorial ([`tutorials/blitz/4_link_predict.py`](https://github.com/dmlc/dgl/tree/master/tutorials/blitz)). I generalised its two-layer model into a configurable N-layer model with a choice of aggregator, and added the Amazon pipeline, the Hit Rate@500 evaluation, the experiment runs and the network analysis.
- The also-bought graph construction and TF-IDF features follow [nhtsai/graph-rec](https://github.com/nhtsai/graph-rec) (UCSD, "Graph-based Product Recommendation"), which applies GraphSAGE and PinSAGE to the same Amazon data.
- The dataset loader follows the example on the dataset page.

## Limitations

- The graph is small (1,150 products) because products with any missing metadata are dropped, and negative sampling builds a dense product-by-product matrix, which would not scale to a full catalogue.
- Edges are directed and not made symmetric, so each layer only aggregates incoming neighbours.
- The hit-rate "true" neighbours include training edges, and retrieval uses Euclidean distance while training uses the dot product.
- Each configuration was run once with one random split; there are no error bars.
- The depth ablation changes depth and width together, so their effects can't be separated.
