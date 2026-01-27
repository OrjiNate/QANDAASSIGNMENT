import argparse
import re
import openai
import os
from dotenv import load_dotenv

load_dotenv()


class LLMQA_CLI:
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        openai.api_key = self.api_key
        self.model = "gpt-3.5-turbo"  # Cost-effective and fast

    def preprocess_question(self, question):
        """Basic text preprocessing"""
        # Lowercase
        question = question.lower()
        # Remove punctuation (keep basic sentence structure)
        question = re.sub(r'[^\w\s?]', '', question)
        # Simple tokenization (split into words)
        tokens = question.split()
        return question, tokens

    def construct_prompt(self, processed_question):
        """Construct the prompt for the LLM"""
        prompt = f"""
        Please answer the following question clearly and concisely:

        Question: {processed_question}

        Provide a helpful and accurate answer.
        """
        return prompt

    def query_llm(self, prompt):
        """Send request to OpenAI API"""
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system",
                     "content": "You are a helpful assistant that provides clear and concise answers."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.7,
                max_tokens=500
            )
            return response.choices[0].message.content
        except openai.error.AuthenticationError:
            return "Error: Invalid API key. Please check your OPENAI_API_KEY."
        except openai.error.RateLimitError:
            return "Error: Rate limit exceeded. Please try again later."
        except Exception as e:
            return f"Error calling OpenAI API: {str(e)}"

    def run(self, question):
        """Main execution flow"""
        print(f"\nOriginal question: {question}")

        # Preprocess
        processed_question, tokens = self.preprocess_question(question)
        print(f"Processed question: {processed_question}")
        print(f"Tokens: {tokens}")

        # Construct prompt
        prompt = self.construct_prompt(processed_question)

        # Get LLM response
        print("\nGetting response from LLM...")
        answer = self.query_llm(prompt)

        # Display result
        print(f"\n=== ANSWER ===")
        print(answer)
        print("==============")


def main():
    parser = argparse.ArgumentParser(description='LLM Q&A System CLI')
    parser.add_argument('--question', '-q', type=str,
                        help='Question to ask the LLM')

    args = parser.parse_args()

    if args.question:
        # Run with command line argument
        qa_system = LLMQA_CLI()
        qa_system.run(args.question)
    else:
        # Interactive mode
        qa_system = LLMQA_CLI()
        print("LLM Q&A System CLI (OpenAI)")
        print("Type 'quit' to exit\n")

        while True:
            question = input("Enter your question: ").strip()
            if question.lower() in ['quit', 'exit', 'q']:
                break
            if question:
                qa_system.run(question)
                print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()