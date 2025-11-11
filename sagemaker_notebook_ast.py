import html
import sqlglot
from sqlglot import expressions as exp
import networkx as nx
import plotly.graph_objects as go
import boto3
import json
from networkx.drawing.nx_pydot import graphviz_layout

# SQL query to analyze

# SQL query to analyze (loaded from external file)
with open("/home/sagemaker-user/AST/query1.sql", "r", encoding="utf-8") as f:
    query = f.read()

# Helpers 
def expression_to_dict(node):
    if not isinstance(node, exp.Expression):
        return str(node)

    node_dict = {
        "type": node.__class__.__name__,
        "sql": node.sql(),
        "args": {}
    }

    for key, value in node.args.items():
        if isinstance(value, list):
            node_dict["args"][key] = [expression_to_dict(v) for v in value if isinstance(v, exp.Expression)]
        elif isinstance(value, exp.Expression):
            node_dict["args"][key] = expression_to_dict(value)
        else:
            node_dict["args"][key] = str(value)

    return node_dict

# Parse SQL
parsed = sqlglot.parse_one(query, read="oracle")

# --- NEW: Export AST to JSON ---
ast_dict = expression_to_dict(parsed)
with open("sql_ast.json", "w") as f:
    json.dump(ast_dict, f, indent=2)

# Build graph
G = nx.DiGraph()
labels = {}
hovers = {}
colors = {}

# Define color mapping for node types
color_map = {
    "Select": "lightblue",
    "From": "lightgreen",
    "Join": "orange",
    "Where": "lightcoral",
    "Func": "plum",
    "Column": "khaki",
    "Table": "lightgray",
    "Alias": "lightyellow",
    "Expression": "white"
}

def get_explanation(node: exp.Expression):
    if isinstance(node, exp.Select):
        return "SELECT clause: defines the columns to retrieve"
    elif isinstance(node, exp.From):
        return "FROM clause: specifies the source tables"
    elif isinstance(node, exp.Join):
        return "JOIN clause: combines rows from two tables"
    elif isinstance(node, exp.Where):
        return "WHERE clause: filters rows based on conditions"
    elif isinstance(node, exp.Column):
        return f"Column reference: {node.sql()}"
    elif isinstance(node, exp.Func):
        return f"Function: {node.sql()}"
    elif isinstance(node, exp.Alias):
        return f"Alias: {node.sql()}"
    elif isinstance(node, exp.Table):
        return f"Table reference: {node.sql()}"
    elif isinstance(node, exp.Expression):
        return f"Expression: {node.sql()}"
    else:
        return f"{node.__class__.__name__}: {node.sql()}"

def get_hover_text(node: exp.Expression):
    explanation = get_explanation(node)
    try:
        full_sql = node.sql(dialect="oracle")
    except Exception:
        full_sql = str(node)
    return f"{html.escape(explanation)}<br>SQL: {html.escape(full_sql)}"

def get_node_color(node: exp.Expression):
    for key in color_map:
        if node.__class__.__name__.startswith(key):
            return color_map[key]
    return "white"

# Traverse and build graph excluding Identifier nodes
for node in parsed.walk():
    if isinstance(node, exp.Identifier):
        continue
    nid = id(node)
    labels[nid] = node.__class__.__name__
    hovers[nid] = get_hover_text(node)
    colors[nid] = get_node_color(node)
    G.add_node(nid)
    for child in node.args.values():
        if isinstance(child, list):
            for c in child:
                if isinstance(c, exp.Expression) and not isinstance(c, exp.Identifier):
                    cid = id(c)
                    labels[cid] = c.__class__.__name__
                    hovers[cid] = get_hover_text(c)
                    colors[cid] = get_node_color(c)
                    G.add_node(cid)
                    G.add_edge(nid, cid)
        elif isinstance(child, exp.Expression) and not isinstance(child, exp.Identifier):
            cid = id(child)
            labels[cid] = child.__class__.__name__
            hovers[cid] = get_hover_text(child)
            colors[cid] = get_node_color(child)
            G.add_node(cid)
            G.add_edge(nid, cid)

# Layout
pos = graphviz_layout(G, prog="dot")

# Plotly data
node_x = [pos[n][0] for n in G.nodes()]
node_y = [pos[n][1] for n in G.nodes()]
node_text = [labels[n] for n in G.nodes()]
node_hover = [hovers[n] for n in G.nodes()]
node_color = [colors[n] for n in G.nodes()]

edge_x, edge_y = [], []
for src, dst in G.edges():
    x0, y0 = pos[src]
    x1, y1 = pos[dst]
    edge_x += [x0, x1, None]
    edge_y += [y0, y1, None]

# Create figure
fig = go.Figure()
fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode='lines',
                         line=dict(color='gray', width=1),
                         hoverinfo='none'))
fig.add_trace(go.Scatter(x=node_x, y=node_y, mode='markers+text',
                         text=node_text, textposition="top center",
                         marker=dict(size=20, color=node_color,
                                     line=dict(width=2, color='black')),
                         hovertext=node_hover,
                         hoverinfo='text'))

fig.update_layout(title="SQL AST Graph with Color-Coded Nodes and Explanatory Hover",
                  xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                  yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                  margin=dict(l=20, r=20, t=40, b=20),
                  hovermode='closest',
                  dragmode='pan')

# Save initial HTML
fig.write_html("explained_sql_ast.html", include_plotlyjs='cdn')

# --- Claude 3 via Bedrock ---
def explain_sql_with_bedrock(sql_query):
    bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")
    messages = [{"role": "user", "content": f"Explain this SQL query:\n{sql_query}"}]
    body = {
        "messages": messages,
        "max_tokens": 1500,
        "temperature": 0.5,
        "top_p": 1.0,
        "anthropic_version": "bedrock-2023-05-31"
    }
    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body)
    )
    result = json.loads(response['body'].read().decode())
    return result["content"][0]["text"]

# Get explanation
explanation = explain_sql_with_bedrock(query)

# Append explanation to HTML
with open("explained_sql_ast.html", "a", encoding="utf-8") as f:
    f.write("<hr><h2>Natural Language Explanation</h2>")
    f.write(f"<pre>{html.escape(explanation)}</pre>")

import boto3
import json
import datetime

def generate_pyspark_script_from_sql(sql_query: str) -> str:
    """
    Uses Claude 3 via Bedrock to convert a SQL query into a full PySpark script.
    Saves the generated script to a timestamped .py file and returns the filename.
    """
    bedrock = boto3.client("bedrock-runtime", region_name="us-east-1")

    messages = [{
        "role": "user",
        "content": f"""Convert the following SQL query into a complete PySpark Python script using DataFrame API.
Include SparkSession setup, comments, and ensure the code is executable. Also, identify and highlight the most important and critical part of the query in the generated code or comments. 
SQL:
{query}
"""
    }]

    body = {
        "messages": messages,
        "max_tokens": 20000,
        "temperature": 0.5,
        "top_p": 1.0,
        "anthropic_version": "bedrock-2023-05-31"
    }

    response = bedrock.invoke_model(
        modelId="anthropic.claude-3-sonnet-20240229-v1:0",
        contentType="application/json",
        accept="application/json",
        body=json.dumps(body)
    )

    result = json.loads(response['body'].read().decode())
    pyspark_code = result["content"][0]["text"]

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"pyspark_script_{timestamp}.py"

    with open(filename, "w", encoding="utf-8") as f:
        f.write(pyspark_code)

    return filename


output_file = generate_pyspark_script_from_sql(query)
print(f"Generated PySpark script saved to: {output_file}")

print("Generated explained_sql_ast.html with AST and explanation.")
