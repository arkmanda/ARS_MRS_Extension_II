import re

with open('/home/arkajit/ARS_MRS_Fixed/simulation.py', 'r') as f:
    content = f.read()

new_return = """        return {
            'env_tracking': {
                'agent_dropout_events': self.env.agent_dropout_events,
                'reintegration_events': self.env.reintegration_events,
                'agent_return_events': self.env.agent_return_events,
                'daily_dropouts': getattr(self.env, 'daily_dropouts', {}),
                'daily_births': getattr(self.env, 'daily_births', {}),
            },
            'episode_metrics': dict(episode_metrics),"""

content = content.replace("        return {\n            'episode_metrics': dict(episode_metrics),", new_return)

with open('/home/arkajit/ARS_MRS_Fixed/simulation.py', 'w') as f:
    f.write(content)

