package main

import (
	"fmt"

	"github.com/harishbabu2007/hybrid-search-engine/internal/tokenizer"
)

func main(){
	corpus := []string {
		"drive driving drived",
	}

	for _, text := range corpus {
		tokens, err := tokenizer.Tokenize(text)
		if (err != nil) {
			fmt.Println(err)
		}

		fmt.Println(tokens)
	}

}