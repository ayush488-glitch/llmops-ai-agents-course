import ast
import sys

for filename in ['agent_loop.py', 'tool_use_pattern.py', 'rag_pipeline.py', 'orchestrator_worker.py', 'eval_pipeline.py', 'trace_logging.py']:
    with open(filename) as f:
        tree = ast.parse(f.read())
    
    classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
    functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
    
    print(f"\n{filename}:")
    print(f"  Classes: {len(classes)}")
    print(f"  Functions: {len(functions)}")
    print(f"  Has docstring: {ast.get_docstring(tree) is not None}")
    print(f"  Has main(): {'main' in functions}")
