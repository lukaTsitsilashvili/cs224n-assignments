# CS224n assignments (Winter 2021)

My work for Stanford CS224n: Natural Language Processing with Deep Learning.

| Folder | Assignment | What it covers |
|---|---|---|
| `a2/` | Word2vec | Naive softmax and negative sampling losses, skip-gram, SGD, trained on the Stanford Sentiment Treebank |
| `a3/` | Dependency parsing | Transition-based parser (`PartialParse`, `minibatch_parse`) and a feed-forward neural parser in PyTorch |
| `a4/` | Neural machine translation | Cherokee to English seq2seq with a bidirectional LSTM encoder, LSTM decoder and global attention |
| `a5/` | Self-attention and pretraining | minGPT fork: span corruption pretraining, finetuning on birth places, and synthesizer attention |

Datasets and trained weights are not stored in this repository (see `.gitignore`).
Download the datasets from the official course materials and put them where the
instructions below say.

## A2: word2vec

```bash
cd a2
bash get_datasets.sh        # downloads the Stanford Sentiment Treebank into utils/datasets
python sgd.py               # SGD sanity check
python word2vec.py          # gradient checks and skip-gram tests
python run.py               # trains 40,000 iterations; writes saved_params_40000.npy and word_vectors.png
```

## A3: dependency parsing

Put the official `data/` folder (`train.conll`, `dev.conll`, `test.conll`, `en-cw.txt`) in `a3/`.

```bash
cd a3
python parser_transitions.py part_c
python parser_transitions.py part_d
python parser_model.py -e -f
python run.py -d            # quick debug run on a small subset
python run.py               # full training and test UAS
```

## A4: neural machine translation

Dependencies: `gpu_requirements.txt` (pip) or `local_env.yml` (conda). The training and test
data are in `chr_en_data/`, and the sentencepiece and vocabulary files are already included.

```bash
cd a4
python sanity_check.py 1d
python sanity_check.py 1e
python sanity_check.py 1f
bash run.sh vocab           # only needed to regenerate the vocabulary
bash run.sh train           # GPU training, writes model.bin
bash run.sh test            # decodes the test set and prints BLEU
```

`run.py` uses embedding and hidden size 1024 and beam size 10 by default. Override them
with `--embed-size`, `--hidden-size` and `--beam-size`.

## A5: self-attention, Transformers and pretraining

Put `wiki.txt`, `birth_places_train.tsv`, `birth_dev.tsv` and `birth_test_inputs.tsv` in
`a5/`.

```bash
cd a5
python src/dataset.py charcorruption       # inspect span corruption examples
python src/london_baseline.py              # accuracy of always predicting London

# no pretraining
python src/run.py finetune vanilla wiki.txt --writing_params_path vanilla.model.params --finetune_corpus_path birth_places_train.tsv
python src/run.py evaluate vanilla wiki.txt --reading_params_path vanilla.model.params --eval_corpus_path birth_dev.tsv --outputs_path vanilla.nopretrain.dev.predictions

# pretrain, finetune, evaluate (use "synthesizer" instead of "vanilla" for the second model)
python src/run.py pretrain vanilla wiki.txt --writing_params_path vanilla.pretrain.params
python src/run.py finetune vanilla wiki.txt --reading_params_path vanilla.pretrain.params --writing_params_path vanilla.finetune.params --finetune_corpus_path birth_places_train.tsv
python src/run.py evaluate vanilla wiki.txt --reading_params_path vanilla.finetune.params --eval_corpus_path birth_dev.tsv --outputs_path vanilla.pretrain.dev.predictions
```

Pretraining takes about 2 hours on a slower GPU and 30 to 40 minutes on a faster one.
A checkpoint is saved after every epoch.
