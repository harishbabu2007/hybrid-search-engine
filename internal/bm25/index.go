package bm25

import (
	"errors"
	"sync"
)


type DocFreqs struct {
	DocID		uint32
	TermFreq 	uint64

	tombstone  	bool
}


type InvertedIndex 		map[string][]DocFreqs
type InvertedIndexSide	map[string]uint32
type DocumentLengths 	map[uint32]uint64

type BM25Index struct {
	inIndex 		InvertedIndex
	inIndexNt		InvertedIndexSide

	docLengths   	DocumentLengths

	totalTokens		uint64
	totalDocs		uint32
	avgDocLength	float64

	mu 				sync.RWMutex
}

var (
	nilTextError = errors.New("nil text or invalid vector dims")
	documentDoesNotExistsError = errors.New("document does not exists")
)



func CreateNewIndex() *BM25Index {
	return &BM25Index{
		inIndex: make(InvertedIndex),
		inIndexNt: make(InvertedIndexSide),

		docLengths: make(DocumentLengths),
		totalTokens: 0,
		totalDocs: 0,
		avgDocLength: 0,
	}
}


func (index* BM25Index) AddNewDocumentToIndex(doc_id uint32, text_tokens []string) error {
	if (len(text_tokens) == 0) {
		return nilTextError
	}
	
	// write lock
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
			tombstone: false,
		})
		index.inIndexNt[term]++
	}

	// update doc_length total_tokens and avg doc length
	index.docLengths[doc_id] = uint64(len(text_tokens))
	index.totalTokens += uint64(len(text_tokens))
	index.totalDocs++
	index.avgDocLength = float64(index.totalTokens) / float64(index.totalDocs)

	return nil
} 

func (index* BM25Index) DeleteDocumentFromIndex(doc_id uint32) error {
	// write lock
	index.mu.Lock()
	defer index.mu.Unlock()

	if _, exists := index.docLengths[doc_id]; !exists {
		return documentDoesNotExistsError	
	}

	// update term freq and inverted index
	for term := range index.inIndex {
		for i := range index.inIndex[term] {
			if index.inIndex[term][i].DocID == doc_id && !index.inIndex[term][i].tombstone {
				index.inIndex[term][i].tombstone = true
				index.inIndexNt[term]--
				break
			}
		}
	}

	// update doc_length total_tokens and avg doc length
	index.totalTokens -= index.docLengths[doc_id]
	index.totalDocs--

	delete(index.docLengths, doc_id)
	
	if index.totalDocs == 0 {
		index.avgDocLength = 0
	} else {
		index.avgDocLength = float64(index.totalTokens) / float64(index.totalDocs)
	}
	
	return nil
}


func (index* BM25Index) UpdateDocumentFromIndex(doc_id uint32, text_tokens []string) error {
	if (len(text_tokens) == 0) {
		return nilTextError
	}
	
	err := index.DeleteDocumentFromIndex(doc_id)
	if (err != nil) {
		return err
	}

	// write lock
	err = index.AddNewDocumentToIndex(doc_id, text_tokens)
	if (err != nil) {
		return err
	}

	return nil
}