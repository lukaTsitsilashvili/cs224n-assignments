# Accuracy of a baseline that predicts "London" for every example in the dev set.
import utils

path = 'birth_dev.tsv'
n_examples = len(open(path).read().splitlines())
total, correct = utils.evaluate_places(path, ['London'] * n_examples)

if total > 0:
    print('Correct: {} out of {}: {}%'.format(correct, total, correct / total * 100))
