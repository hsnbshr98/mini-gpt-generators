from datasets import load_dataset

# Poetry dataset for project idea #8.
# This dataset has columns such as Content, Author, Poem name, Age, and Type.
dataset = load_dataset("merve/poetry")

split_name = "train" if "train" in dataset else list(dataset.keys())[0]
poems = dataset[split_name]

print(f"Loaded split: {split_name}")
print(f"Number of poems: {len(poems)}")
print("Columns:", poems.column_names)

# Helper function
def get_first_available(item, possible_keys, default=""):
    for key in possible_keys:
        if key in item and item[key] is not None:
            value = str(item[key]).strip()
            if value:
                return value
    return default

count = 0

with open("data.txt", "w", encoding="utf-8") as f:
    for item in poems:
        title = get_first_available(
            item,
            ["Poem name", "poem name", "title", "Title", "poem_name"],
            "Untitled"
        )
        author = get_first_available(
            item,
            ["Author", "author", "Poet", "poet"],
            "Unknown"
        )
        content = get_first_available(
            item,
            ["Content", "content", "Poem", "poem", "text", "Text"],
            ""
        )

        if not content:
            continue

        f.write("=== POEM ===\n")
        f.write(f"Title: {title}\n")
        f.write(f"Author: {author}\n")
        f.write("Poem:\n")
        f.write(content.strip() + "\n")
        f.write("=== END ===\n\n")
        count += 1

print(f"data.txt created successfully with {count} poems.")
