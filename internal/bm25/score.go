package bm25

import "math"

const norm_b = 0.75
const tf_k1 = 1.2

type BM25Scores map[uint32]float64   // doc_id to score


func (bm_index *BM25Index) GetBM25Score(query_tokens []string) BM25Scores {
	bm_index.mu.RLock()
	defer bm_index.mu.RUnlock()

	scores := make(BM25Scores)

	if (bm_index.totalDocs == 0) {
		return scores
	}

	index := bm_index.inIndex
	total_docs := len(bm_index.docLengths)
	doc_lengths := bm_index.docLengths
	avg_doc_length := bm_index.avgDocLength


	for _, term := range query_tokens {
		if _, exists := index[term]; !exists {
			continue
		}

		// inverse document frequency score Robertson-Sparck Jones IDF
		n_t := float64(bm_index.inIndexNt[term])
		idf_score := math.Log( ( float64(total_docs) - n_t + 0.5 )/( n_t + 0.5 ) + 1 )


		for _, docFreq := range index[term] {
			// neglect tombstones
			if (docFreq.tombstone) {
				continue
			}

			// document's length
			D := doc_lengths[docFreq.DocID]
			term_freq := docFreq.TermFreq
			
			// length normalization factor
			len_norm_factor := 1 - norm_b + norm_b*(float64(D)/avg_doc_length)

			// term frequency component
			tf_component := ( float64(term_freq)*(tf_k1 + 1) ) / ( float64(term_freq) + tf_k1*len_norm_factor )
			
			scores[docFreq.DocID] += idf_score*tf_component
		}
	}

	return scores
}