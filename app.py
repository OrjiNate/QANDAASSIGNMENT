import streamlit as st
import re
import openai
import os
from dotenv import load_dotenv

load_dotenv()


class LLMQA_Web:
    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        openai.api_key = self.api_key
        self.model = "gpt-3.5-turbo"

    def preprocess_question(self, question):
        """Basic text preprocessing"""
        question = question.lower()
        question = re.sub(r'[^\w\s?]', '', question)
        tokens = question.split()
        return question, tokens

    def query_llm(self, processed_question):
        """Send request to OpenAI API"""
        try:
            response = openai.ChatCompletion.create(
                model=self.model,
                messages=[
                    {"role": "system",
                     "content": "You are a helpful assistant that provides clear and concise answers."},
                    {"role": "user", "content": f"Please answer this question: {processed_question}"}
                ],
                temperature=0.7,
                max_tokens=500
            )
            return response.choices[0].message.content
        except openai.error.AuthenticationError:
            return "❌ Error: Invalid API key. Please check your OPENAI_API_KEY environment variable."
        except openai.error.RateLimitError:
            return "⚠️ Error: Rate limit exceeded. Please try again in a moment."
        except Exception as e:
            return f"❌ Error: {str(e)}"


def main():
    st.set_page_config(
        page_title="LLM Q&A System - OpenAI",
        page_icon="🤖",
        layout="centered"
    )

    st.title("🤖 LLM Question-Answering System")
    st.markdown("**Using OpenAI GPT-3.5 Turbo**")
    st.markdown("Ask any question and get AI-powered answers!")

    # Initialize system
    if 'qa_system' not in st.session_state:
        st.session_state.qa_system = LLMQA_Web()

    # Sidebar for information
    with st.sidebar:
        st.header("About")
        st.markdown("""
        This Q&A system:
        - Preprocesses your question (lowercase, tokenization)
        - Sends it to OpenAI's GPT-3.5 Turbo
        - Displays the AI-generated answer
        """)
        st.markdown("---")
        st.markmary("**Model:** GPT-3.5 Turbo")

    # Question input
    question = st.text_area(
        "Enter your question:",
        placeholder="What is the capital of France? Explain why it's significant.",
        height=100
    )

    if st.button("Get Answer", type="primary"):
        if question.strip():
            with st.spinner("Processing your question..."):
                # Preprocess
                processed_question, tokens = st.session_state.qa_system.preprocess_question(question)

                # Display processing steps
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("📝 Original Question")
                    st.write(question)

                with col2:
                    st.subheader("🔧 Processed Question")
                    st.write(processed_question)
                    st.write(f"**Tokens:** {len(tokens)}")

                st.markdown("---")

                # Get and display answer
                st.subheader("🤖 AI Answer")
                answer = st.session_state.qa_system.query_llm(processed_question)
                st.write(answer)
        else:
            st.warning("Please enter a question!")


if __name__ == "__main__":
    main()