from typing import List, Dict
import networkx as nx
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.tokenize import sent_tokenize

TEMPORAL_DECAY = 0.92
GRAPH_DECAY = 0.92

class MultiAgentGraphRAG:
    def __init__(self, sentence_model, device="cuda"):
        """
        Initialize the GraphRAG retriever for multi-agent systems.
        
        Args:
            embedding_model: Sentence transformer model for semantic embeddings
        """
        self.encoder = sentence_model
        self.graph = nx.DiGraph()
        self.message_history = []
        self.role_embeddings = {}
        
    def build_graph(self, conversation_data: Dict):
        """
        Build a directed graph from conversation history.
        
        Nodes: Agents (roles)
        Edges: Messages with temporal weights
        """
        # Parse the context to extract roles and messages
        messages = self._parse_conversation(conversation_data)
        # Add nodes for each unique role
        roles = set()
        for msg in messages:
            role = msg.get('role')
            if role and role != 'system':
                roles.add(role)
                if not self.graph.has_node(role):
                    self.graph.add_node(role, message_count=0)
        
        # Add edges with temporal weights
        for idx, msg in enumerate(messages):
            sender = msg.get('role')
            content = msg.get('content', '')
            
            if sender and sender != 'system':
                # Store message with embedding
                self.message_history.append({
                    'index': idx,
                    'sender': sender,
                    'content': content,
                    'timestamp': idx  # Using index as temporal marker
                })
                
                # Update node
                self.graph.nodes[sender]['message_count'] += 1
                
                # Add edges to other roles (conversation flow)
                if idx > 0:
                    prev_msg = messages[idx - 1]
                    prev_sender = prev_msg.get('role')
                    
                    if prev_sender and prev_sender != 'system' and prev_sender != sender:
                        # Temporal weight: more recent = higher weight
                        temporal_weight = 1.0 / (len(messages) - idx + 1)
                        
                        if self.graph.has_edge(prev_sender, sender):
                            # Increment existing edge weight
                            self.graph[prev_sender][sender]['weight'] += temporal_weight
                            self.graph[prev_sender][sender]['count'] += 1
                        else:
                            self.graph.add_edge(prev_sender, sender, 
                                              weight=temporal_weight, 
                                              count=1)
        
        # Store role embeddings (aggregate of all messages from that role)
        for role in roles:
            role_messages = [msg['content'] for msg in self.message_history 
                           if msg['sender'] == role]
            if role_messages:
                combined_text = ' '.join(role_messages)
                self.role_embeddings[role] = self.encoder.encode(combined_text)
    
    def _parse_conversation(self, conversation_data: Dict) -> List[Dict]:
        """Parse the conversation structure from the input JSON."""
        for i in conversation_data:
            if 'name' in i:
                i['role'] = i['role']+'_'+i['name']
        return conversation_data
    
    def retrieve(self, query: Dict, threshold: float = 0.5) -> List[Dict]:
        """
        Retrieve relevant context based on query.
        
        Args:
            query: Query dictionary with 'content' and target role
            top_k: Number of top messages to retrieve
            alpha: Weight for semantic similarity (0-1)
            beta: Weight for temporal recency (0-1)
            gamma: Weight for graph distance (0-1)
            
        Returns:
            List of relevant messages with scores
        """
        query_text = query.get('content', '')
        target_role = query.get('role', None)
        
        # Encode query
        query_embedding = self.encoder.encode([query_text], normalize_embeddings=True)
        
        results = []
        
        for msg in self.message_history:
            idx = msg['index']
            sender = msg['sender']
            
            # 1. Semantic Similarity Score
            sentences = sent_tokenize(msg['content'])
            sentence_embeddings = self.encoder.encode(sentences, normalize_embeddings=True)
            semantic_scores = cosine_similarity(query_embedding, sentence_embeddings)[0]

            # msg_embedding = self.message_embeddings[idx]
            # semantic_score = cosine_similarity(
            #     query_embedding.reshape(1, -1),
            #     msg_embedding.reshape(1, -1)
            # )[0][0]
            
            # 2. Temporal Recency Score (more recent = higher)
            max_idx = max([m['index'] for m in self.message_history])
            temporal_score = TEMPORAL_DECAY**(max_idx-idx)
            
            # 3. Graph Distance Score
            if target_role and target_role in self.graph and sender in self.graph:
                try:
                    # Shortest path length (lower = better)
                    path_length = nx.shortest_path_length(
                        self.graph, source=sender, target=target_role
                    )
                    # Normalize: closer = higher score
                    graph_score = GRAPH_DECAY**(path_length)
                except nx.NetworkXNoPath:
                    # No path exists, use low score
                    graph_score = 0.85
                
                # Also consider role relevance
                # if target_role in self.role_embeddings:
                #     role_similarity = cosine_similarity(
                #         self.role_embeddings[sender].reshape(1, -1),
                #         self.role_embeddings[target_role].reshape(1, -1)
                #     )[0][0]
                #     graph_score = (graph_score + role_similarity) / 2
            else:
                # If no target role, use sender's centrality
                if sender in self.graph:
                    centrality = nx.degree_centrality(self.graph)[sender]
                    graph_score = centrality
                else:
                    graph_score = 0.85
            
            # Combined Score
            for sc_i in range(len(semantic_scores)):
                final_score = semantic_scores[sc_i]  * temporal_score * graph_score
                results.append({
                    'anchor_content': sentences[sc_i],
                    'score': final_score,
                    'semantic_score': semantic_scores[sc_i],
                    'temporal_score': temporal_score,
                    'graph_score': graph_score
                })
        # print("\nThis is anchor_sentences:\n")
        # for i in results:
        #     if i['score']>=threshold:
        #         print(i['score'],' ',i)
        return [i for i in results if i['score']>=threshold]