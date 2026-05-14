from datasets import load_dataset

dataset = load_dataset("iamtarun/python_code_instructions_18k_alpaca")

with open("data.txt", "w", encoding="utf-8") as f:
    # for item in dataset["train"].select(range(5000)):
    for item in dataset["train"]:
        instruction = item.get("instruction", "")
        output = item.get("output", "")

        if instruction and output:
            f.write("### Instruction:\n")
            f.write(instruction.strip() + "\n\n")
            f.write("### Code:\n")
            f.write(output.strip() + "\n\n")