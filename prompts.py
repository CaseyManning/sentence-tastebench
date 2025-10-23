def generate_good(sentence: str) -> str:
    return f"Rewrite the following sentence to be better, along whatever axis is most important. It could be more clear, more interesting, have more emotional depth, etc. Sentence: \"{sentence}\". Do not return any text other than the rewritten sentence."

def generate_bad(sentence: str) -> str:
    return f"Rewrite the following sentence to be purposefully worse, as if it was written by a less talented writer. Sentence: \"{sentence}\". Do not return any text other than the rewritten sentence."

def rate(good_sentence: str) -> str:
    return f"Rate the following sentence on a scale of 1 to 100, where 1 is very poor writing, and 100 is very good writing. Sentence: \"{good_sentence}\". Do not return any text other than the rating"