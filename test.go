package main

import (
	"math"
	"math/rand"
	"sort"
)

type Vector []float64

type VectorNeighbors map[uint32][][]uint32

type HNSWIndex struct {
	maxConnections uint32

	vec2Neighbors VectorNeighbors
	vec2Embeds    map[uint32]Vector

	highestLayer uint32
}

type SearchResult struct {
	ID         uint32
	Similarity float64
}

func NewHNSWIndex(maxConnections uint32) *HNSWIndex {
	if maxConnections == 0 {
		maxConnections = 16
	}

	return &HNSWIndex{
		maxConnections: maxConnections,
		vec2Neighbors:  make(VectorNeighbors),
		vec2Embeds:     make(map[uint32]Vector),
	}
}

// assignLayer assigns a maximum layer using a 50% probability.
func (h *HNSWIndex) assignLayer() uint32 {
	var layer uint32

	for rand.Float64() > 0.5 {
		layer++
	}

	return layer
}

// Insert adds a vector to the index and connects it to its neighbors.
func (h *HNSWIndex) Insert(embedding Vector) uint32 {
	vectorID := uint32(len(h.vec2Embeds))
	maxLayer := h.assignLayer()

	// Store the embedding.
	h.vec2Embeds[vectorID] = append(Vector(nil), embedding...)

	// Initialize neighbor lists for all layers.
	h.vec2Neighbors[vectorID] = make([][]uint32, maxLayer+1)

	// First vector doesn't need graph connections.
	if len(h.vec2Embeds) == 1 {
		h.highestLayer = maxLayer
		return vectorID
	}

	// Find the current entry point.
	entryPoint := h.findEntryPoint()

	// Start at the highest existing layer.
	currentEntry := entryPoint

	// Navigate upper layers greedily until reaching
	// the highest layer of the new vector.
	for layer := h.highestLayer; layer > maxLayer; layer-- {
		currentEntry = h.greedySearch(
			embedding,
			currentEntry,
			layer,
		)
	}

	// Search and connect at every shared layer.
	candidatesByLayer := make(map[uint32][]uint32)

	topLayer := maxLayer
	if topLayer > h.highestLayer {
		topLayer = h.highestLayer
	}

	efConstruction := uint32(50)

	for layer := int(topLayer); layer >= 0; layer-- {
		candidates := h.searchLayer(
			embedding,
			[]uint32{currentEntry},
			uint32(layer),
			efConstruction,
		)

		candidatesByLayer[uint32(layer)] = candidates

		// Connect the new vector to its best candidates.
		h.makeConnections(
			vectorID,
			candidates,
			uint32(layer),
		)

		// Best candidate becomes the entry point
		// for the next lower layer.
		if len(candidates) > 0 {
			currentEntry = candidates[0]
		}
	}

	if maxLayer > h.highestLayer {
		h.highestLayer = maxLayer
	}

	return vectorID
}

// CosineSimilarity calculates cosine similarity between two vectors.
func (h *HNSWIndex) CosineSimilarity(a, b Vector) float64 {
	if len(a) != len(b) || len(a) == 0 {
		return 0
	}

	var dotProduct float64
	var normA float64
	var normB float64

	for i := range a {
		dotProduct += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}

	if normA == 0 || normB == 0 {
		return 0
	}

	return dotProduct / (math.Sqrt(normA) * math.Sqrt(normB))
}

// similarity returns the similarity between two indexed vectors.
func (h *HNSWIndex) similarity(a, b uint32) float64 {
	return h.CosineSimilarity(
		h.vec2Embeds[a],
		h.vec2Embeds[b],
	)
}

// findEntryPoint finds a vector that exists at the highest layer.
func (h *HNSWIndex) findEntryPoint() uint32 {
	for id, neighbors := range h.vec2Neighbors {
		if uint32(len(neighbors)) > h.highestLayer {
			return id
		}
	}

	return 0
}

// greedySearch navigates a layer until it reaches a local optimum.
func (h *HNSWIndex) greedySearch(
	query Vector,
	entryPoint uint32,
	layer uint32,
) uint32 {
	current := entryPoint
	currentSimilarity := h.CosineSimilarity(
		query,
		h.vec2Embeds[current],
	)

	for {
		if !h.hasLayer(current, layer) {
			return current
		}

		improved := false

		for _, neighbor := range h.vec2Neighbors[current][layer] {
			similarity := h.CosineSimilarity(
				query,
				h.vec2Embeds[neighbor],
			)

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
func (h *HNSWIndex) searchLayer(
	query Vector,
	entryPoints []uint32,
	layer uint32,
	ef uint32,
) []uint32 {
	if ef == 0 {
		return nil
	}

	visited := make(map[uint32]struct{})

	candidates := make([]uint32, 0)
	best := make([]uint32, 0)

	// Initialize the search.
	for _, id := range entryPoints {
		if !h.hasLayer(id, layer) {
			continue
		}

		if _, exists := visited[id]; exists {
			continue
		}

		visited[id] = struct{}{}

		candidates = append(candidates, id)
		best = append(best, id)
	}

	// Explore the most promising candidate first.
	for len(candidates) > 0 {
		sort.Slice(candidates, func(i, j int) bool {
			return h.CosineSimilarity(
				query,
				h.vec2Embeds[candidates[i]],
			) > h.CosineSimilarity(
				query,
				h.vec2Embeds[candidates[j]],
			)
		})

		current := candidates[0]
		candidates = candidates[1:]

		currentSimilarity := h.CosineSimilarity(
			query,
			h.vec2Embeds[current],
		)

		// Stop when the best unexplored candidate
		// cannot improve the current result set.
		if uint32(len(best)) >= ef {
			worst := best[len(best)-1]

			if currentSimilarity < h.CosineSimilarity(
				query,
				h.vec2Embeds[worst],
			) {
				break
			}
		}

		if !h.hasLayer(current, layer) {
			continue
		}

		for _, neighbor := range h.vec2Neighbors[current][layer] {
			if _, exists := visited[neighbor]; exists {
				continue
			}

			visited[neighbor] = struct{}{}

			similarity := h.CosineSimilarity(
				query,
				h.vec2Embeds[neighbor],
			)

			candidates = append(candidates, neighbor)

			best = append(best, neighbor)

			// Keep only the best ef results.
			sort.Slice(best, func(i, j int) bool {
				return h.CosineSimilarity(
					query,
					h.vec2Embeds[best[i]],
				) > h.CosineSimilarity(
					query,
					h.vec2Embeds[best[j]],
				)
			})

			if uint32(len(best)) > ef {
				best = best[:ef]
			}

			_ = similarity
		}
	}

	return best
}

// Search searches through the hierarchical graph.
// Returns candidates grouped by layer.
func (h *HNSWIndex) Search(
	query Vector,
	numCandidates uint32,
) map[uint32][]uint32 {
	results := make(map[uint32][]uint32)

	if len(h.vec2Embeds) == 0 || numCandidates == 0 {
		return results
	}

	entryPoint := h.findEntryPoint()

	currentEntries := []uint32{entryPoint}

	for layer := int(h.highestLayer); layer >= 0; layer-- {
		candidates := h.searchLayer(
			query,
			currentEntries,
			uint32(layer),
			numCandidates,
		)

		results[uint32(layer)] = candidates

		if len(candidates) > 0 {
			currentEntries = []uint32{candidates[0]}
		}
	}

	return results
}

// makeConnections creates bidirectional connections.
func (h *HNSWIndex) makeConnections(
	newVectorID uint32,
	candidates []uint32,
	layer uint32,
) {
	if !h.hasLayer(newVectorID, layer) {
		return
	}

	limit := int(h.maxConnections)

	if len(candidates) > limit {
		candidates = candidates[:limit]
	}

	for _, candidateID := range candidates {
		if candidateID == newVectorID {
			continue
		}

		if !h.hasLayer(candidateID, layer) {
			continue
		}

		// Connect new vector -> candidate.
		h.vec2Neighbors[newVectorID][layer] = append(
			h.vec2Neighbors[newVectorID][layer],
			candidateID,
		)

		// Connect candidate -> new vector.
		h.vec2Neighbors[candidateID][layer] = append(
			h.vec2Neighbors[candidateID][layer],
			newVectorID,
		)

		// Enforce the connection limit on the candidate.
		h.pruneNeighbors(candidateID, layer)
	}

	// Enforce the connection limit on the new vector.
	h.pruneNeighbors(newVectorID, layer)
}

// pruneNeighbors retains the most similar neighbors.
func (h *HNSWIndex) pruneNeighbors(
	vectorID uint32,
	layer uint32,
) {
	if !h.hasLayer(vectorID, layer) {
		return
	}

	neighbors := h.vec2Neighbors[vectorID][layer]

	// Remove duplicates.
	seen := make(map[uint32]struct{})
	unique := make([]uint32, 0, len(neighbors))

	for _, id := range neighbors {
		if id == vectorID {
			continue
		}

		if _, exists := seen[id]; exists {
			continue
		}

		seen[id] = struct{}{}
		unique = append(unique, id)
	}

	// Sort by similarity to the current vector.
	sort.Slice(unique, func(i, j int) bool {
		return h.similarity(vectorID, unique[i]) >
			h.similarity(vectorID, unique[j])
	})

	if uint32(len(unique)) > h.maxConnections {
		unique = unique[:h.maxConnections]
	}

	h.vec2Neighbors[vectorID][layer] = unique
}

// hasLayer checks whether a vector exists at a particular layer.
func (h *HNSWIndex) hasLayer(
	vectorID uint32,
	layer uint32,
) bool {
	neighbors, exists := h.vec2Neighbors[vectorID]

	return exists && uint32(len(neighbors)) > layer
}

// Query returns the top-K most similar vectors.
func (h *HNSWIndex) Query(
	query Vector,
	k uint32,
) []SearchResult {
	if len(h.vec2Embeds) == 0 || k == 0 {
		return nil
	}

	// efSearch should be larger than k for better recall.
	efSearch := k * 2

	if efSearch < 50 {
		efSearch = 50
	}

	candidatesByLayer := h.Search(query, efSearch)

	candidates := candidatesByLayer[0]

	results := make([]SearchResult, 0, len(candidates))

	for _, id := range candidates {
		results = append(results, SearchResult{
			ID: id,
			Similarity: h.CosineSimilarity(
				query,
				h.vec2Embeds[id],
			),
		})
	}

	sort.Slice(results, func(i, j int) bool {
		return results[i].Similarity > results[j].Similarity
	})

	if uint32(len(results)) > k {
		results = results[:k]
	}

	return results
}
