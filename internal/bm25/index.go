package bm25


type DocFreqs struct {
	DocID		uint32
	TermFreq 	uint32
}
type InvertedIndex 		map[string][]DocFreqs
type DocumentLengths 	map[uint32]uint32
type TermFreqs 			map[string]uint32


type BM25Index struct {
	in_index 		InvertedIndex
	term_freqs     	TermFreqs

	doc_lengths 	DocumentLengths
	avg_doc_length	uint32
}