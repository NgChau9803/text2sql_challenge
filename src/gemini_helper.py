"""
Gemini API Helper for Schema Understanding

Uses Gemini to:
1. Map user question entities to correct tables/columns
2. Understand business context from domain description
3. Disambiguate vague terms ("total", "highest", etc.)
"""
import os
import json
import re

# Note: Install google-genai
# pip install google-genai

# Try importing, handle if not installed
try:
    from google import genai
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("Warning: google-genai not installed. Gemini features disabled.")

from config import GEMINI_CONFIG


class GeminiSchemaLinker:
    """
    Use Gemini to understand schema and link entities from user questions.
    Gemini is used ONLY for schema understanding, not for SQL generation.
    """

    def __init__(self, api_key=None):
        if not GEMINI_AVAILABLE:
            raise ImportError("google-genai not installed. Run: pip install google-genai")

        if api_key is None:
            api_key = os.environ.get('GEMINI_API_KEY')

        if api_key:
            self.client = genai.Client(api_key=api_key)
            self.model_name = GEMINI_CONFIG['model_name']
        else:
            raise ValueError("Gemini API key not provided. Set GEMINI_API_KEY environment variable.")

    def parse_schema(self, sql_context):
        """
        Parse CREATE TABLE statements to extract table and column information.

        Args:
            sql_context: String containing CREATE TABLE statements

        Returns:
            List of dicts with table info: [{'table': 'name', 'columns': ['col1', 'col2', ...]}]
        """
        tables = []
        # Match CREATE TABLE statements
        pattern = r"CREATE TABLE (\w+)\s*\((.*?)\);"
        matches = re.findall(pattern, sql_context, re.IGNORECASE | re.DOTALL)

        for table_name, columns_str in matches:
            columns = []
            # Extract column names
            col_pattern = r"(\w+)\s+(?:VARCHAR|INT|TEXT|FLOAT|DOUBLE|DATE|TIMESTAMP|BOOLEAN|BIGINT|SMALLINT|DECIMAL)"
            col_matches = re.findall(col_pattern, columns_str, re.IGNORECASE)
            columns.extend(col_matches)

            tables.append({
                'table': table_name,
                'columns': columns
            })

        return tables

    def link_entities(self, question, sql_context, domain_description=""):
        """
        Use Gemini to map question entities to schema elements.

        Args:
            question: Natural language question
            sql_context: CREATE TABLE statements
            domain_description: Domain description from dataset

        Returns:
            Dict with schema mapping: {
                'tables': ['table1', 'table2'],
                'columns': ['column1', 'column2'],
                'reasoning': '...'
            }
        """
        # Parse schema
        tables = self.parse_schema(sql_context)

        if not tables:
            return {'tables': [], 'columns': [], 'reasoning': 'No tables found in context'}

        # Build prompt for Gemini
        schema_str = "\n".join([
            f"Table: {t['table']}, Columns: {', '.join(t['columns'])}"
            for t in tables
        ])

        prompt = f"""You are a database expert helping to understand user questions.

Domain: {domain_description}

Schema:
{schema_str}

Question: {question}

Based on the question and schema, identify:
1. Which tables are relevant? (return as JSON list)
2. Which columns are needed? (return as JSON list)
3. Brief reasoning for your selection

Return in JSON format:
{{
  "tables": ["table1", ...],
  "columns": ["column1", ...],
  "reasoning": "brief explanation"
}}
"""

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config={
                    'temperature': GEMINI_CONFIG['temperature'],
                    'max_output_tokens': GEMINI_CONFIG['max_output_tokens']
                }
            )

            # Parse JSON response
            response_text = response.text
            # Extract JSON from response
            json_match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                return result
            else:
                return {'tables': [], 'columns': [], 'reasoning': 'Failed to parse Gemini response'}

        except Exception as e:
            print(f"Error calling Gemini: {e}")
            return {'tables': [], 'columns': [], 'reasoning': f'Error: {str(e)}'}

    def enhance_input(self, question, sql_context, domain_description=""):
        """
        Create an enhanced input that includes schema hints from Gemini.

        This is used to improve the decoder-only model's understanding.

        Args:
            question: Natural language question
            sql_context: CREATE TABLE statements
            domain_description: Domain description

        Returns:
            Enhanced question string with schema hints
        """
        link_result = self.link_entities(question, sql_context, domain_description)

        # Create enhanced input
        tables_hint = ", ".join(link_result.get('tables', []))
        columns_hint = ", ".join(link_result.get('columns', []))

        enhanced = f"""Question: {question}
Tables: {tables_hint if tables_hint else 'unknown'}
Columns: {columns_hint if columns_hint else 'unknown'}"""

        return enhanced, link_result


if __name__ == "__main__":
    # Test Gemini schema linker
    print("Testing Gemini Schema Linker...")

    if not GEMINI_AVAILABLE:
        print("Gemini not available. Skipping test.")
    else:
        api_key = os.environ.get('GEMINI_API_KEY')
        if not api_key:
            print("Set GEMINI_API_KEY environment variable to test.")
        else:
            linker = GeminiSchemaLinker(api_key)

            # Test with sample context
            context = """
            CREATE TABLE salesperson (salesperson_id INT, name TEXT, region TEXT);
            CREATE TABLE timber_sales (sales_id INT, salesperson_id INT, volume REAL, sale_date DATE);
            """

            question = "What is the total volume of timber sold by each salesperson?"

            result = linker.link_entities(question, context, "forestry")
            print(f"Link result: {result}")