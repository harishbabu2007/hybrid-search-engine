package bm25

import "math"

var (
	norm_b = 0.75
	tf_k1 = 1.2
)

type BM25Scores map[uint32]float64


func GetBM25Score(query_tokens []string, bm_index *BM25Index) BM25Scores {
	scores := make(BM25Scores)

	index := bm_index.in_index
	total_docs := len(bm_index.doc_lengths)
	doc_lengths := bm_index.doc_lengths
	avg_doc_length := bm_index.avg_doc_length
	term_freqs := bm_index.term_freqs


	for _, term := range query_tokens {
		if _, exists := index[term]; !exists {
			continue
		}

		// inverse document frequency score Robertson-Sparck Jones IDF
		n_t := float64(len(index[term]))
		idf_score := math.Log( ( float64(total_docs) - n_t + 0.5 )/( n_t + 0.5 ) + 1 )


		for _, docFreq := range index[term] {
			// document's length
			D := doc_lengths[docFreq.DocID]
			
			// length normalization factor
			len_norm_factor := 1 - norm_b + norm_b*float64(D/avg_doc_length)

			// term frequency component
			tf_component := ( float64(term_freqs[term])*(tf_k1 + 1) ) / ( float64(term_freqs[term]) + tf_k1*len_norm_factor )
			
			scores[docFreq.DocID] += idf_score*tf_component
		}
	}

	return scores
}