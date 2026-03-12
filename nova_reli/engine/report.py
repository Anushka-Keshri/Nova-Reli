"""
Result reporting module for NovaReli evaluation engine.

This module defines the ResultReporter class that generates human-readable
explanations and recommendations using Amazon Nova Lite. The reporter takes
evaluation results from the ScoreAggregator and run data from the RunLoader,
then uses Nova Lite to produce natural language insights about agent performance.
"""

import json
from typing import Dict, Any


class ResultReporter:
    """
    Generates explanations and recommendations using Amazon Nova Lite.
    
    The ResultReporter is responsible for:
    - Generating natural language explanations of evaluation results
    - Generating actionable recommendations for improvement
    - Formatting results for dashboard visualization
    - Handling API errors gracefully with fallback messages
    
    The reporter uses Amazon Nova 2 Lite (amazon.nova-2-lite-v1:0) via AWS
    Bedrock to produce intelligent, context-aware explanations and suggestions.
    
    Attributes:
        bedrock_client: boto3 Bedrock Runtime client for Nova model invocations
    """
    
    def __init__(self, bedrock_client):
        """
        Initialize the reporter with a Bedrock client.
        
        Args:
            bedrock_client: boto3 bedrock-runtime client instance for invoking
                Nova models via AWS Bedrock
        """
        self.bedrock_client = bedrock_client
    
    def generate_report(self, evaluation_results: Dict[str, Any], run_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate comprehensive report with explanations and recommendations.
        
        This method takes the raw evaluation results from the ScoreAggregator
        and the original run data, then generates human-readable explanations
        and actionable recommendations using Nova Lite. The report includes
        all scores, dimension breakdowns, and AI-generated insights.
        
        Args:
            evaluation_results: Dictionary from ScoreAggregator containing:
                - nova_reli_score (float): Weighted composite score (0-100)
                - dimension_scores (Dict): Results from each scorer
            run_data: Dictionary from RunLoader containing:
                - task (str): Description of the agent's task
                - expected_steps (List[str]): Expected action sequence
                - actual_steps (List[str]): Actual actions taken
                - final_state (Dict): Final state achieved
                - Other optional fields
        
        Returns:
            Dictionary with:
                - nova_reli_score (float): Overall score (0-100)
                - dimension_scores (Dict): Breakdown by dimension
                - explanation (str): Nova Lite generated explanation
                - recommendations (str): Nova Lite generated suggestions
                - task (str): Original task description
        
        Example:
            >>> reporter = ResultReporter(bedrock_client)
            >>> report = reporter.generate_report(eval_results, run_data)
            >>> print(report['explanation'])
            "The agent achieved a strong overall score of 85.5/100..."
        """
        # Generate Nova Lite explanation
        explanation = self._generate_explanation(evaluation_results, run_data)
        
        # Generate Nova Lite recommendations
        recommendations = self._generate_recommendations(evaluation_results, run_data)
        
        return {
            "nova_reli_score": evaluation_results['nova_reli_score'],
            "dimension_scores": evaluation_results['dimension_scores'],
            "explanation": explanation,
            "recommendations": recommendations,
            "task": run_data['task']
        }
    
    def _generate_explanation(self, results: Dict[str, Any], run_data: Dict[str, Any]) -> str:
        """
        Use Nova Lite to generate natural language explanation.
        
        This method constructs a prompt with the evaluation results and task
        context, then invokes Nova Lite to generate a clear, concise explanation
        of what the scores mean and what went well or poorly.
        
        Args:
            results: Evaluation results from ScoreAggregator
            run_data: Original run data from RunLoader
        
        Returns:
            Natural language explanation string (2-3 sentences)
        """
        try:
            prompt = f"""Analyze this agent evaluation and provide a clear explanation of the results.

Task: {run_data['task']}
NovaReli Score: {results['nova_reli_score']:.1f}/100

Dimension Scores:
- Outcome: {results['dimension_scores']['Outcome']['score']:.1f}/100
- Behavioral: {results['dimension_scores']['Behavioral']['score']:.1f}/100
- Visual: {results['dimension_scores']['Visual']['score']:.1f}/100

Provide a 2-3 sentence explanation of what these scores mean and what went well or poorly."""
            
            response = self.bedrock_client.invoke_model(
                modelId="amazon.nova-2-lite-v1:0",
                body=json.dumps({
                    "messages": [{"role": "user", "content": prompt}],
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 512,
                    "inferenceConfig": {"temperature": 0.7}
                })
            )
            
            # Parse response - handle different response formats
            response_body = json.loads(response['body'].read())
            
            # Try different response formats
            if 'output' in response_body:
                if isinstance(response_body['output'], dict):
                    if 'text' in response_body['output']:
                        return response_body['output']['text']
                    elif 'message' in response_body['output']:
                        return response_body['output']['message']['content'][0]['text']
                elif isinstance(response_body['output'], str):
                    return response_body['output']
            
            # Fallback if format is unexpected
            return f"The agent achieved a NovaReli Score of {results['nova_reli_score']:.1f}/100 across three dimensions: Outcome ({results['dimension_scores']['Outcome']['score']:.1f}), Behavioral ({results['dimension_scores']['Behavioral']['score']:.1f}), and Visual ({results['dimension_scores']['Visual']['score']:.1f})."
            
        except Exception as e:
            # Fallback explanation if Nova Lite fails
            return f"The agent achieved a NovaReli Score of {results['nova_reli_score']:.1f}/100. Outcome: {results['dimension_scores']['Outcome']['score']:.1f}, Behavioral: {results['dimension_scores']['Behavioral']['score']:.1f}, Visual: {results['dimension_scores']['Visual']['score']:.1f}. (Error generating detailed explanation: {str(e)})"
    
    def _generate_recommendations(self, results: Dict[str, Any], run_data: Dict[str, Any]) -> str:
        """
        Use Nova Lite to generate improvement recommendations.
        
        This method identifies the lowest-scoring dimension and uses Nova Lite
        to generate specific, actionable recommendations for improvement. If
        all scores are high (>=80), it returns a positive message.
        
        Args:
            results: Evaluation results from ScoreAggregator
            run_data: Original run data from RunLoader
        
        Returns:
            Natural language recommendations string (2-3 specific suggestions)
        """
        try:
            # Find lowest scoring dimension
            scores = results['dimension_scores']
            lowest_dim = min(scores.keys(), key=lambda k: scores[k]['score'])
            lowest_score = scores[lowest_dim]['score']
            
            # If all scores are high, return positive message
            if lowest_score >= 80:
                return "Excellent performance! No major improvements needed. The agent demonstrated strong reliability across all dimensions."
            
            prompt = f"""The agent scored lowest in {lowest_dim} ({lowest_score:.1f}/100).

Task: {run_data['task']}

Details: {scores[lowest_dim]['details']}

Provide 2-3 specific, actionable recommendations to improve this dimension."""
            
            response = self.bedrock_client.invoke_model(
                modelId="amazon.nova-2-lite-v1:0",
                body=json.dumps({
                    "messages": [{"role": "user", "content": prompt}],
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 512,
                    "inferenceConfig": {"temperature": 0.7}
                })
            )
            
            # Parse response - handle different response formats
            response_body = json.loads(response['body'].read())
            
            # Try different response formats
            if 'output' in response_body:
                if isinstance(response_body['output'], dict):
                    if 'text' in response_body['output']:
                        return response_body['output']['text']
                    elif 'message' in response_body['output']:
                        return response_body['output']['message']['content'][0]['text']
                elif isinstance(response_body['output'], str):
                    return response_body['output']
            
            # Fallback if format is unexpected
            return f"Focus on improving {lowest_dim} performance (current score: {lowest_score:.1f}/100). Review the dimension details and adjust the agent's behavior accordingly."
            
        except Exception as e:
            # Fallback recommendations if Nova Lite fails
            scores = results['dimension_scores']
            lowest_dim = min(scores.keys(), key=lambda k: scores[k]['score'])
            lowest_score = scores[lowest_dim]['score']
            
            if lowest_score >= 80:
                return "Excellent performance! No major improvements needed."
            
            return f"Focus on improving {lowest_dim} performance (current score: {lowest_score:.1f}/100). (Error generating detailed recommendations: {str(e)})"
