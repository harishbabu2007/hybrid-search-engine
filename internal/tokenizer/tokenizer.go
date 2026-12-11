package tokenizer

import (
	"errors"
	"strings"
	"unicode"

	"github.com/kljensen/snowball"
	_ "github.com/kljensen/snowball"
	"golang.org/x/text/unicode/norm"
)

// Some error consts
var (
	stringIsEmptyError = errors.New("string is empty")
	errorInStemming = errors.New("error with stemming")
)


// Tokenize 
// Unicode normalization, tokenization, lowercasing, stop word removal, stemming
func Tokenize(text string) ([]string, error) {
	// unicode norm
	normalized := norm.NFC.String(text)
	if (normalized == "")  {
		return nil, stringIsEmptyError
	}

	// tokenize
	tokens := tokenizeWordsOnly(normalized)

	// lowercase
	for i := range tokens {
		tokens[i] = strings.ToLower(tokens[i])
	}

	// remove stop words
	tokens_removed_stopwords := filterStopWords(tokens)

	// stemming, I will stick to english only :)
	for i := range tokens_removed_stopwords {
		stemmed, err := snowball.Stem(tokens_removed_stopwords[i], "english", true)
		if (err != nil) {
			return nil, errorInStemming
		}

		tokens_removed_stopwords[i] = stemmed
	}

	return tokens_removed_stopwords, nil
}



// tokenize on whitespace and punctuations
func tokenizeWordsOnly(text string) []string {
	// Split on any whitespace or punctuation rune
	isSeparator := func(r rune) bool {
		return unicode.IsSpace(r) || unicode.IsPunct(r)
	}

	return strings.FieldsFunc(text, isSeparator)
}