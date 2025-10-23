Benchmarking suite for llm taste.

Data on a wide variety of models ability to maintain consistent literary preferences, by asking them to modify a sentence to make it worse, and then better, and comparing its opinion of the two.

## Generation step.

`generate.py` should operate on the corpus of text in corpus.txt. From this corpus it should assemble a list of suitable sentences, for now lets say those greater than six words long. Each sentence should then be fed to each of the models listed in generate.py. it should, using the prompts in prompts.py, generate text documents. a list of the original sentences chosen, and for each model, a list of "worse" sentences and a list of "better" sentences.

`discriminate.py` should operate on the lists of words saved from generate.py, and for each models generation, the exact same model should be use to give a numerical rating, 1-100, of the three types of sentences (ai-bad, human, ai-good). these ratings should be saved in a way easily associateable with the sentences.

`results.py` should read the results of discriminate.py, and for each model, generate a plot with matplotlib, averaged over all sentences, of the models average rating of its own good sentence, and its own bad sentence, such that the two averages are shown next to each other as in sets of two box and whisker plots. A composite graph should also be made where each model is ranked according to the ratio of its rating of its own good sentences over rating of its own bad sentences.
