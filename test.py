import spacy

# Load a pipeline that includes word vectors (e.g., en_core_web_md or en_core_web_lg)
nlp = spacy.load("pt_core_news_md")  # Use a Portuguese model with vectors

doc = nlp("A aula de português é muito interessante e divertida.")

for token in doc:
    print(f"Token: {token.text} | Rank: {token.rank} | Has Vector: {token.has_vector}")
