import re
import collections
from tqdm import tqdm

def get_word_freqs(text):
    """
    Splits the text into words and counts their frequency.
    We use a simple regex to find words.
    """
    # 1. Find all words (sequences of letters) and convert to lowercase
    words = re.findall(r'\b\w+\b', text.lower())

    # 2. Count the frequency of each word
    # (Hint: use collections.Counter)
    return dict(collections.Counter(words))

def initialize_bpe_corpus(word_freqs):
    """
    Converts word frequencies into the BPE-ready format
    and creates the initial character vocabulary.
    """
    bpe_corpus = collections.defaultdict(int)
    initial_vocab = set()

    for word, freq in word_freqs.items():
        # 1. Create the tuple format for the word
        # e.g., "hello" -> ('h', 'e', 'l', 'l', 'o', '</w>')
        word_tuple = tuple(word) + ('</w>',)

        # 2. Store its frequency
        bpe_corpus[word_tuple] = freq

        # 3. Add all individual characters to the initial vocab
        for char in word_tuple:
            initial_vocab.add(char)

    return bpe_corpus, sorted(list(initial_vocab))

def get_pair_stats(bpe_corpus):
    """Counts the frequency of all adjacent symbol pairs."""
    stats = collections.defaultdict(int)
    for word_tuple, freq in bpe_corpus.items():
        # Iterate over all adjacent pairs in the word_tuple
        for i in range(len(word_tuple) - 1):
            # 1. Get the pair
            pair = (word_tuple[i], word_tuple[i+1])

            #
            # 2. Increment its count by the word's frequency
            stats[pair] += freq
    return stats

def merge_pair(best_pair, bpe_corpus):
    """Merges the 'best_pair' into a new symbol in the corpus."""
    new_bpe_corpus = collections.defaultdict(int)
    new_symbol = "".join(best_pair) # e.g., ('t', 'h') -> 'th'

    for word_tuple, freq in bpe_corpus.items():
        new_word_tuple = []
        i = 0
        while i < len(word_tuple):
            # 1. Check if we've found the 'best_pair' at this position
            if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i+1]) == best_pair:
                # 2. If yes, append the new_symbol
                new_word_tuple.append(new_symbol)
                #
                # 3. Skip over both original symbols
                i += 2
            else:
                # 4. If no, just append the current symbol
                new_word_tuple.append(word_tuple[i])
                # 5. Move to the next symbol
                i += 1

        # Add the newly merged word_tuple to the new corpus
        new_bpe_corpus[tuple(new_word_tuple)] = freq

    return new_bpe_corpus

def train_bpe(raw_corpus, num_merges):
    """Trains a BPE tokenizer on a raw text corpus."""

    # 1. Initialize the corpus and vocab from Part 1
    word_freqs = get_word_freqs(raw_corpus)
    bpe_corpus, vocab = initialize_bpe_corpus(word_freqs)

    merges = [] # This will be our *ordered* list of merge rules

    for i in tqdm(range(num_merges), desc="Training BPE"):
        # 2. Get pair stats
        stats = get_pair_stats(bpe_corpus)

        # 3. If stats is empty, we're done
        if not stats:
            print("No more pairs to merge.")
            break

        # 4. Find the most frequent pair
        # (Hint: use max(stats, key=stats.get))
        best_pair = max(stats, key=stats.get)

        # 5. Store this merge rule
        merges.append(best_pair)

        # 6. Add the new symbol to the vocab
        vocab.append("".join(best_pair))

        # 7. Merge the pair in the corpus
        bpe_corpus = merge_pair(best_pair, bpe_corpus)

    # 8. Create the final vocab and merge dictionaries
    # We use a dict for fast lookup
    final_vocab = {token: idx for idx, token in enumerate(vocab)}
    # We use a dict to store the *rank* (order) of merges
    final_merges = {pair: idx for idx, pair in enumerate(merges)}

    return final_vocab, final_merges

class BPETokenizer:
    def __init__(self, vocab, merges):
        # vocab: {token: id}
        # merges: {(pair_tuple): rank}
        self.vocab = vocab
        self.merges = merges
        # Create an "unknown" token ID
        self.unk_token_id = self.vocab.get('<UNK>', 0)

    def tokenize(self, text):
        """Encodes a new string into a list of token IDs."""

        # 1. Pre-tokenize the text into words
        words = re.findall(r'\b\w+\b', text.lower())
        all_token_ids = []

        for word in words:
            # 2. Convert word to list of symbols
            symbols = list(word) + ['</w>']

            while True:
                # 3. Find all current adjacent pairs
                pairs = [(symbols[i], symbols[i+1]) for i in range(len(symbols) - 1)]

                # 4. Find the best merge rule (lowest rank) that applies
                #    to any of the current 'pairs'
                best_pair_to_merge = None
                min_rank = float('inf')

                for pair in pairs:
                    if pair in self.merges and self.merges[pair] < min_rank:
                        best_pair_to_merge = pair
                        min_rank = self.merges[pair]
                        ### YOUR CODE HERE ###

                # 5. If no valid merges are found, we're done with this word
                if best_pair_to_merge is None:
                    break

                # 6. Otherwise, merge the 'best_pair_to_merge'
                #    (This logic is identical to merge_pair, but on a list)
                new_symbols = []
                i = 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i+1]) == best_pair_to_merge:
                        new_symbols.append("".join(best_pair_to_merge))
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

            # 7. Convert final symbols to token IDs
            for symbol in symbols:
                # Use .get() to fall back to the UNK token ID
                token_id = self.vocab.get(symbol, self.unk_token_id)
                all_token_ids.append(token_id)

        return all_token_ids