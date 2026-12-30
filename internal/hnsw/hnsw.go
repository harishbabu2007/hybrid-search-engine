package hnsw

import (
	"sort"
	"sync"
)


const efConst = uint32(50)


type Vector	[]float64
type VectorNeighbors map[uint32][][]uint32

type HNSWIndex struct {
	maxConnections		uint32
	highestLayer		uint32

	neighbors			VectorNeighbors
	embeddings			map[uint32]Vector
	documents			map[uint32]string

	mu 					sync.RWMutex
}



// create new index
func CreateNewHNSWIndex(maxConnections uint32) *HNSWIndex {
	if maxConnections == 0 {
		maxConnections = 16
	}

	return &HNSWIndex{
		maxConnections: maxConnections,
		neighbors: make(map[uint32][][]uint32),
		embeddings: make(map[uint32]Vector),
		documents: make(map[uint32]string),
	}
}




// insert new doc/vector into the index
func (index *HNSWIndex) Insert(doc_id uint32, embedding Vector, document_data string) {
	index.mu.Lock()
	defer index.mu.Unlock()

	// set embeddings and documents
	index.embeddings[doc_id] = embedding
	index.documents[doc_id] = document_data

	// get the layer it got promoted at max
	maxLayer := assignLayer()

	if len(index.embeddings) == 1 {
		index.highestLayer = maxLayer
		return
	}

	// find highest entry point
	entryPoint := index.findEntryPoint()

	// start at the highest existing layer.
	currentEntry := entryPoint

	// navigate upper layers greedily until reaching
	// the highest layer of the new vector.
	for layer := index.highestLayer; layer > maxLayer; layer-- {
		currentEntry = index.greedySearch(
			embedding,
			currentEntry,
			layer,
		)
	}

	// search and connect at every shared layer.
	candidatesByLayer := make(map[uint32][]uint32)
	
	topLayer := maxLayer
	if topLayer > index.highestLayer {
		topLayer = index.highestLayer
	}


	for layer := int(topLayer); layer >= 0; layer-- {
		candidates := index.searchLayer(
			embedding,
			[]uint32{currentEntry},
			uint32(layer),
			efConst,
		)

		candidatesByLayer[uint32(layer)] = candidates

		// TODO ... need to make connections now

		// best candidate becomes the entry point for the next lower layer.
		if len(candidates) > 0 {
			currentEntry = candidates[0]
		}
	}

	if maxLayer > index.highestLayer {
		index.highestLayer = maxLayer
	}
}



// greedySearch navigates a layer until it reaches a local optimum.
func (index *HNSWIndex) greedySearch(query Vector, entryPoint uint32, layer uint32) uint32 {
	current := entryPoint
	currentSimilarity := cosSimilarity(query, index.embeddings[current])

	for {
		if !index.hasLayer(current, layer) {
			return current
		}

		improved := false

		// check neighbors of current in the same layer
		for _, neighbor := range index.neighbors[current][layer] {
			similarity := cosSimilarity(query, index.embeddings[neighbor])

			if similarity > currentSimilarity {
				current = neighbor
				currentSimilarity = similarity
				improved = true
			}
		}

		if !improved {
			return current
		}
	}
}



// searchLayer performs beam search within a specific layer.
// Returns the best ef candidates ordered by similarity.
func (index *HNSWIndex) searchLayer(query Vector, entryPoints []uint32, layer uint32, ef uint32) []uint32 {
	if ef == 0 {
		return nil
	}

	visited := make(map[uint32]struct{})

	candidates := make([]uint32, 0)
	best := make([]uint32, 0)

	// Initialize the search.
	for _, id := range entryPoints {
		if !index.hasLayer(id, layer) {
			continue
		}

		if _, exists := visited[id]; exists {
			continue
		}

		visited[id] = struct{}{}

		candidates = append(candidates, id)
		best = append(best, id)
	}

	// Explore the most promising candidate first
	for len(candidates) > 0 {
		sort.Slice(candidates, func(i, j int) bool {
			return cosSimilarity(query, index.embeddings[candidates[i]]) > 
				cosSimilarity(query, index.embeddings[candidates[j]])
		})

		current := candidates[0]
		candidates = candidates[1:]

		currentSimilarity := cosSimilarity(query, index.embeddings[current])
		
		// Stop when the best unexplored candidate cannot improve the current result set.
		if uint32(len(best)) >= ef {
			worst := best[len(best)-1]

			if currentSimilarity < cosSimilarity(query, index.embeddings[worst]) {
				break
			}
		}

		// only check in the current layer only... dont jump to other layers
		if !index.hasLayer(current, layer) {
			continue
		}

		for _, neighbor := range index.neighbors[current][layer] {
			if _, exists := visited[neighbor]; exists {
				continue
			}

			visited[neighbor] = struct{}{}

			candidates = append(candidates, neighbor)
			best = append(best, neighbor)

			sort.Slice(best, func(i, j int) bool {
				return cosSimilarity(query, index.embeddings[best[i]]) > 
					cosSimilarity(query, index.embeddings[best[j]])
			})

			if uint32(len(best)) > ef {
				best = best[:ef]
			}
		}
	}

	return best
}