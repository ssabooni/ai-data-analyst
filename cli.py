#!/usr/bin/env python3
"""
Interactive CLI for testing the Multi-Agent System.

Usage:
    python cli.py
    python cli.py --api-url http://localhost:8001
"""

import click
import requests
import json
from typing import Optional, Dict, Any
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt, Confirm
from rich.table import Table
from rich import box

console = Console()


class AgentCLI:
    """CLI interface for the multi-agent system."""

    def __init__(self, api_url: str):
        self.api_url = api_url.rstrip('/')
        self.thread_id: Optional[str] = None
        self.session = requests.Session()

    def send_message(self, message: str, uploaded_files: list | None = None) -> Dict[str, Any]:
        """Send a message to the agent."""
        url = f"{self.api_url}/api/chat"
        payload = {
            "message": message,
            "thread_id": self.thread_id,
            "uploaded_files": uploaded_files or []
        }

        try:
            response = self.session.post(url, json=payload, timeout=30)
            response.raise_for_status()
            data = response.json()

            # Store thread ID for conversation continuity
            if 'thread_id' in data:
                self.thread_id = data['thread_id']

            return data
        except requests.exceptions.RequestException as e:
            console.print(f"[bold red]Error:[/bold red] Failed to communicate with API: {e}")
            return {}

    def approve_task(self, approved: bool) -> Dict[str, Any]:
        """Send approval/rejection for a pending task."""
        url = f"{self.api_url}/api/approve"
        payload = {
            "thread_id": self.thread_id,
            "approved": approved
        }

        try:
            response = self.session.post(url, json=payload, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            console.print(f"[bold red]Error:[/bold red] Failed to send approval: {e}")
            return {}

    def display_response(self, response: Dict[str, Any]):
        """Display the agent's response with rich formatting."""
        if not response:
            return

        # Display mode indicator
        mode = response.get('mode', 'unknown')
        mode_colors = {
            'chat': 'cyan',
            'interactive': 'yellow',
            'planning': 'magenta'
        }
        mode_color = mode_colors.get(mode, 'white')

        console.print(f"\n[bold {mode_color}]Mode: {mode.upper()}[/bold {mode_color}]")

        # Display main message
        message = response.get('message', '')
        if message:
            console.print(Panel(
                Markdown(message),
                title="[bold green]Agent Response[/bold green]",
                border_style="green"
            ))

        # Display plan if in planning mode
        if response.get('plan'):
            self.display_plan(response['plan'])

    def display_plan(self, plan: Dict[str, Any]):
        """Display the execution plan with task status."""
        tasks = plan.get('tasks', [])
        if not tasks:
            return

        table = Table(
            title="📋 Execution Plan",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan"
        )

        table.add_column("#", justify="right", style="cyan", width=3)
        table.add_column("Status", justify="center", width=12)
        table.add_column("Approval", justify="center", width=10)
        table.add_column("Description", style="white")

        for i, task in enumerate(tasks, 1):
            status = task.get('status', 'pending').upper()
            requires_approval = task.get('requires_approval', False)
            description = task.get('description', 'N/A')

            # Status emoji and color
            status_map = {
                'PENDING': ('⏳', 'yellow'),
                'IN_PROGRESS': ('🔄', 'blue'),
                'COMPLETED': ('✅', 'green'),
                'FAILED': ('❌', 'red'),
                'SKIPPED': ('⏭️', 'dim')
            }
            status_emoji, status_color = status_map.get(status, ('❓', 'white'))

            # Approval indicator
            approval_text = "⚠️ YES" if requires_approval else "✓ NO"
            approval_color = "red" if requires_approval else "green"

            table.add_row(
                str(i),
                f"[{status_color}]{status_emoji} {status}[/{status_color}]",
                f"[{approval_color}]{approval_text}[/{approval_color}]",
                description
            )

        console.print(table)

        # Show progress
        current_index = plan.get('current_task_index', 0)
        total = len(tasks)
        progress = (current_index / total * 100) if total > 0 else 0
        console.print(f"\n[bold]Progress:[/bold] {current_index}/{total} tasks completed ({progress:.1f}%)")

    def handle_approval(self, approval_data: Dict[str, Any]) -> bool:
        """Handle approval request and return user's decision."""
        console.print("\n" + "="*70)
        console.print("[bold red]⚠️  APPROVAL REQUIRED[/bold red]")
        console.print("="*70)

        # Display the question
        question = approval_data.get('question', 'Approve this task?')
        console.print(f"\n[bold yellow]{question}[/bold yellow]\n")

        # Display task details
        task = approval_data.get('task', {})
        if task:
            console.print("[bold]Task Details:[/bold]")
            console.print(f"  Description: {task.get('description', 'N/A')}")
            console.print(f"  Tool: {task.get('tool_name', 'N/A')}")

            tool_args = task.get('tool_args', {})
            if tool_args:
                console.print(f"  Arguments:")
                for key, value in tool_args.items():
                    console.print(f"    • {key}: {value}")

        console.print("\n" + "="*70 + "\n")

        # Get user decision
        approved = Confirm.ask(
            "[bold cyan]Do you approve this action?[/bold cyan]",
            default=False
        )

        return approved

    def run_conversation(self):
        """Main conversation loop."""
        console.print(Panel.fit(
            "[bold cyan]Multi-Agent System - Interactive CLI[/bold cyan]\n\n"
            "Chat with the AI agent using natural language.\n"
            "The agent can analyze files, create plans, and execute tasks.\n\n"
            "[dim]Type 'exit' or 'quit' to end the conversation.[/dim]",
            border_style="cyan"
        ))

        # Check if server is available
        try:
            health_response = self.session.get(f"{self.api_url}/api/health", timeout=5)
            health_response.raise_for_status()
            console.print("[green]✓ Connected to API server[/green]\n")
        except Exception as e:
            console.print(f"[red]✗ Cannot connect to API server at {self.api_url}[/red]")
            console.print(f"[dim]Error: {e}[/dim]\n")
            return

        while True:
            try:
                # Get user input
                user_input = Prompt.ask("\n[bold blue]You[/bold blue]")

                if not user_input.strip():
                    continue

                # Check for exit commands
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    console.print("\n[cyan]Goodbye! 👋[/cyan]")
                    break

                # Send message to agent
                with console.status("[bold yellow]Agent is thinking...[/bold yellow]"):
                    response = self.send_message(user_input)

                if not response:
                    continue

                # Display response
                self.display_response(response)

                # Handle approval if required
                while response.get('requires_approval'):
                    approval_data = response.get('approval_data')
                    if not approval_data:
                        console.print("[yellow]Warning: Approval required but no approval data provided[/yellow]")
                        break

                    # Get user's approval decision
                    approved = self.handle_approval(approval_data)

                    # Send approval response
                    with console.status(
                        f"[bold yellow]{'Executing' if approved else 'Skipping'} task...[/bold yellow]"
                    ):
                        response = self.approve_task(approved)

                    if not response:
                        console.print("[red]Error: No response from approval[/red]")
                        break

                    # Display the result
                    self.display_response(response)

                    # Continue the loop if another approval is needed
                    if not response.get('requires_approval'):
                        # Check if workflow is completed
                        if response.get('completed'):
                            console.print("\n[bold green]✅ Workflow completed successfully![/bold green]")
                        break

            except KeyboardInterrupt:
                console.print("\n\n[yellow]Interrupted. Type 'exit' to quit.[/yellow]")
                continue
            except Exception as e:
                console.print(f"\n[bold red]Error:[/bold red] {e}")
                continue


@click.command()
@click.option(
    '--api-url',
    default='http://localhost:8001',
    help='URL of the multi-agent system API',
    show_default=True
)
@click.option(
    '--test',
    is_flag=True,
    help='Run a test query and exit'
)
def main(api_url: str, test: bool):
    """Interactive CLI for the Multi-Agent System."""
    cli = AgentCLI(api_url)

    if test:
        # Run a simple test
        console.print("[cyan]Running test query...[/cyan]\n")
        response = cli.send_message("Hello! What can you do?")
        cli.display_response(response)
        return

    # Start interactive conversation
    cli.run_conversation()


if __name__ == '__main__':
    main()
