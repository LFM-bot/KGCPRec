# Knowledge-Guided Contrastive Preference Modeling for Sequential Recommendation
This is the code for our paper ***K***nowledge-***G***uided ***C***ontrastive ***P***reference Modeling for Sequential ***Rec***ommendation (KGCPRec).

## Requirements
We use the following environment:
* Python 3.8
* Pytorch 2.3.1
* numpy 1.24.3
* tqdm 4.64.4
## Datasets
Amazon and Yelp datasets are used for experiments, which can be found in the following links:
* Amazon: http://jmcauley.ucsd.edu/data/amazon/
* Last-FM: https://grouplens.org/datasets/hetrec-2011/

The processed datasets are included in the [dataset] folder. Due to space limitations (maximum 50MB for supplementary materials), we only provide three datasets (e.g., Grocery, Sports, and Last-FM). All datasets will be publicly available after acceptance.
## Quick Start
You can run KGCPRec with the following code:
```
python runKGCPRec.py --dataset grocery --use_linear --insert_ratio 0.4 --substitute_ratio 0.6 --lamda_seq 0.1 

python runKGCPRec.py --dataset sports --use_linear --insert_ratio 0.3 --substitute_ratio 0.6 --lamda_seq 0.1 
```


