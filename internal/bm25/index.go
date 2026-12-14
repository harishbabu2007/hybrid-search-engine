package bm25

import (
	"errors"
	"sync"
)


type DocFreqs struct {
	DocID		uint32
	TermFreq 	uint64
}


type InvertedIndex 		map[string][]DocFreqs
type DocumentLengths 	map[uint32]uint64

type BM25Index struct {
	inIndex 		InvertedIndex

	docLengths   	DocumentLengths

	totalTokens		uint64
	total_docs		uint64
	avgDocLength	float64

	mu 				sync.RWMutex
}

var (
	nilTextError = errors.New("nil text or invalid vector dims")
)



func CreateNewIndex() *BM25Index {
	return &BM25Index{
		inIndex: make(InvertedIndex),

		docLengths: make(DocumentLengths),
		totalTokens: 0,
		total_docs: 0,
		avgDocLength: 0,
	}
}

func (index* BM25Index) AddNewDocumentToIndex(doc_id uint32, text_tokens []string) error {
	if (len(text_tokens) == 0) {
		return nilTextError
	}
	
	index.mu.Lock()
	defer index.mu.Unlock()

	// update term freq and inverted index
	freqs := make(map[string]uint64)
	for _, term := range text_tokens {
		freqs[term]++
	}

	for term, freq := range freqs {
		index.inIndex[term] = append(index.inIndex[term], DocFreqs{
			DocID: doc_id,
			TermFreq: freq,
		})
	}

	// update doc_length total_tokens and avg doc length
	index.docLengths[doc_id] += uint64(len(text_tokens))
	index.totalTokens += uint64(len(text_tokens))
	index.total_docs++
	index.avgDocLength = float64(index.totalTokens) / float64(index.total_docs)

	return nil
} 