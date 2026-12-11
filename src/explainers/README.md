### Running SHAP Explanations on Gene models

This will explain how to run GradientExplainer on pretrained drug-prediction models

## Gettting shap rankings.

This code expects you to have pretrained models for every drug with known putative targets as well as the necessary
curated gene data.

Run all scripts from `src`. To get the SHAP gene rankings, run

```
python -m explainers.run_shap <path/to/pretrained/models> <path/to/write/results>
```

The script will produce both rankings and statistics in the results folder. Your paths should be relative to the project root. For example,
if your model path is `results/my_models`, the script will look in `cse559/results/my_models`.

**IMPORTANT**: The script will attempt to load checkpoints from model files that look like `<drug_id>_all_data.pt`. If you're files
do not look like this, you'll need to edit the source code on line ~138.

The script is programmed to run concurrently on all available gpus, so having more will speed up the program.

## Running the SHAP shuffle test

The shuffle takes the training data and shuffles the responses before retraining the model and getting SHAP rankings again.
It does this repeatedly to gather statistics about how often, on average, the model selects a target gene in the top-k by chance.
Conseqently, it takes the same amount of time as regular SHAP multiplied by the number of shuffles, and this does not even include model
training time. For this reason, a few drugs are randomly sampled for the shuffle test(with a fixed seed).

Running the shuffle script is similar to the shap script:

```
python -m explainers.shap_shuffle_pipeline <path/to/pretrained/models> <path/to/write/results> <number_of_shuffles>
```

The script also requires that all pretrained models exist. Having multiple gpus is highly reccomended.


