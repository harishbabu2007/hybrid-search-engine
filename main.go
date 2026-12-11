package main

import (
	"fmt"

	"github.com/harishbabu2007/hybrid-search-engine/internal/tokenizer"
)

func main(){
	corpus := []string {
		"Hi! my name is Harish",
		"im currently, Running and Driving.. and i drove my car",
		"The code is [coming][going]",
	}

	for _, text := range corpus {
		tokens, err := tokenizer.Tokenize(text)
		if (err != nil) {
			fmt.Println(err)
		}

		fmt.Println(tokens)
	}

}