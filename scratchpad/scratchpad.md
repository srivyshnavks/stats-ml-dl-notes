# LLM Deep Dive

1. Tokenization, BPE (example with code implementation and walkthrough)
2. Token embeddings, positional embeddings intuiton, and different types and evolution
    a. Example of what dense embeddings could represent (Ex: for animals, 1st dim maybe ears, 2nd legs, 3rd fur, 4th, plant, etc)
3. Building blocks of LLM (Transformer architecture)
4. embedding layer - token IDs to embeddings
5. Why positional embeddings are used
    a. learned PE vs sinusoidal
    b. Rotrary PR (RoPE)
6. Necessity of Language Modelling Head and its contents, process and dimensions that lead to softmax
    a. Unembedding layer uses transpose of embedding matrix of size d x V
    b. removing LM head for fine tuning
7. Encoder-only LLM training - teacher forcing
8. Understanding self-atttention (Q, K, V)

-----

Word2Vec, and how RNNs initially used Word2Vec for translation by creating context embeddings

how attention was used with RNNs initially
attention and masked attention
BiLSTM + attention

BERT (bert-base-uncased) processes text: WordPiece tokenization with a roughly 30,000-token vocabulary, input embeddings built from token, segment, and position embeddings, and a 12-layer, 768-dimensional encoder with about 110M parameters. We looked at the outputs for "quick brown fox," comparing last_hidden_state (shape 1×5×768) and pooler_output (shape 1×768), and how contextual embeddings change between "quick brown fox" and "slow brown fox." We then saw that "quick" and "brown" get only slightly different vectors in "quick brown cat" because bidirectional attention lets the final word influence every token. Finally, we contrasted BERT's contextual, subword-based approach with the static, whole-word vectors of Word2vec.





---

sentiment analysis - naive bayes implementation (count vectorizer -> tfidfTransformer -> clf)
Attention + Mamba (state space model)


---



# Multi-Modal Information Retrival
Read on OKF - Open Knowledge Format by Google - parallel to RAGs

preparing corpus- 
tokenize, remove stop words, stem/lemma, create inverted index (posting list)

classic IT Models - boolean, vector, probabilistic

Boolean - term document incidence matrix (BoW but boolean)
Boolean model - creates the term-document incidence matrix and perform boolean algebra (and or not) on the matrix and query to fetch relevant chunks
but this doesnt scale well. it also deals with very simplistic queries
also bad for large number of documents, as the matrix (n_documents X n_terms) will be very large. 
to overcome this, we use inverted index or postings list (probability based linked list)
linear algebra is then used on the inverted index to retrieve the required docs  
many limitations to this, especially its exact match and no partial match, and also no ranking. 

ranked retrival models - use term document count matrix instead of incidence matrix to have absolute count, we can rank docs based on counts.
calculate term-frequncy, then tf-idf (deep dive how it works)

weighting for query and documents can differ
main disadvantage of this vector model is that position of words is not captured, and it runs on every model

Binary Independence Model - maintains a TF boolean matrix that captures presence of terms actoss documents, and for any given query, it filters out only the docs with the terms
for the results, we can have cosine sim score and also a probability relevance score from the matrix doc fetch
this too still fails, as it does not capture position of terms, and looks for exact match

stemming and lemmatization
no problem on stemmers. 

check positional index with upgraded posting lists - convert inverted index to - for each term, keep doc: term_position pairs.
major drawback of this approach is size.

query expansion - increase recall; based on word synonyms

moving towards Dense Vectors and Dense Retrival setup 
intuitive understanding of what dense vectors can represent
understand how bert is trained and how it is used for retrival; how docs are chunked and embedded
trained using contrastive learning - Dense Passage Retrival Training explained, including -ve log likelihood loss fn; in-batch negatives (InfoNCE Loss)
ColBERT - how it is specialized for retrivals

FAISS Index - flat index and HNSW (with a probability skip list)
HNSW - graph based approx ANN algo to speed up similarity search

Storage issue - product quantization 
