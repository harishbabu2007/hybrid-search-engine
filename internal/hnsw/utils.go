package hnsw

import (
	"math"
	"math/rand"
)

// assign layer by coin flip
func assignLayer() uint32 {
	var layer uint32 =  0

	for rand.Float64() > 0.5 {
		layer++;
	}

	return layer
}


// finds a vector that exists at the highest layer
func (index *HNSWIndex) findEntryPoint() uint32 {
	for id, neighbors := range index.neighbors {
		if uint32(len(neighbors)) > index.highestLayer {
			return id
		}
	}

	return 0
}


// simple cosine similarity
func cosSimilarity(vector1, vector2 Vector) float64 {
	if len(vector1) != len(vector2) {
		return 0
	}

	var dot_product float64 = 0.0
	var norm1 float64 = 0.0
	var norm2 float64 = 0.0

	for i := range vector1 {
		dot_product += vector1[i] * vector2[i]
		norm1 += vector1[i] * vector1[i]
		norm2 += vector2[i] * vector2[i]
	}

	if norm1 == 0 || norm2 == 0 {
		return 0
	}

	norm1 = math.Sqrt(norm1)
	norm2 = math.Sqrt(norm2)

	return dot_product / (norm1 * norm2)
}


// check if vector is in a layer or not
func (index *HNSWIndex) hasLayer(vector_id, layer uint32) bool {
	neighbors, exists := index.embeddings[vector_id]

	return exists && uint32(len(neighbors)) > layer
}