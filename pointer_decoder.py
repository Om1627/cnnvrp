import torch
import torch.nn as nn
import torch.nn.functional as F


class ViARPointerDecoder(nn.Module):
    """
    Autoregressive pointer decoder for CVRP.

    Supports either GRU or LSTM through rnn_type="GRU" or "LSTM".

    Node convention:
        0       = depot
        1..N    = customers

    Capacity convention:
        norm_demands are divided by vehicle capacity, so the initial
        remaining capacity is 1.0.

    Training:
        Pass target_sequence with shape (B, T), beginning with depot 0.
        Example: [0, 4, 2, 0, 1, 3, 0]
        The decoder predicts target_sequence[:, 1:].

    Inference:
        Leave target_sequence=None. The decoder greedily constructs a route.
    """

    def __init__(
        self,
        embedding_dim=128,
        hidden_dim=128,
        rnn_type="GRU",
        dropout=0.1,
    ):
        super().__init__()

        rnn_type = rnn_type.upper()
        if rnn_type not in {"GRU", "LSTM"}:
            raise ValueError("rnn_type must be either 'GRU' or 'LSTM'.")

        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.rnn_type = rnn_type

        # Previous node embedding + remaining vehicle capacity.
        self.rnn_input = nn.Linear(embedding_dim + 1, hidden_dim)

        if rnn_type == "GRU":
            self.rnn = nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )
        else:
            self.rnn = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                batch_first=True,
            )

        # Initialize the recurrent state from the encoded instance.
        self.initial_hidden = nn.Linear(embedding_dim, hidden_dim)
        self.initial_cell = (
            nn.Linear(embedding_dim, hidden_dim) if rnn_type == "LSTM" else None
        )

        # Additive pointer attention.
        self.encoder_projection = nn.Linear(embedding_dim, hidden_dim, bias=False)
        self.decoder_projection = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.pointer_vector = nn.Linear(hidden_dim, 1, bias=False)

        self.dropout = nn.Dropout(dropout)

    def _initial_state(self, node_embeddings):
        pooled = node_embeddings.mean(dim=1)
        hidden = torch.tanh(self.initial_hidden(pooled)).unsqueeze(0)

        if self.rnn_type == "GRU":
            return hidden

        cell = torch.tanh(self.initial_cell(pooled)).unsqueeze(0)
        return hidden, cell

    def _rnn_step(self, previous_node_embedding, remaining_capacity, state):
        rnn_input = torch.cat(
            [previous_node_embedding, remaining_capacity.unsqueeze(-1)],
            dim=-1,
        )
        rnn_input = torch.tanh(self.rnn_input(rnn_input)).unsqueeze(1)
        output, state = self.rnn(rnn_input, state)
        return self.dropout(output.squeeze(1)), state

    def _pointer_logits(self, decoder_state, projected_nodes):
        scores = self.pointer_vector(
            torch.tanh(
                projected_nodes
                + self.decoder_projection(decoder_state).unsqueeze(1)
            )
        ).squeeze(-1)
        # Clip logits to [-10, 10]; masking is applied afterwards.
        return 10.0 * torch.tanh(scores)

    @staticmethod
    def _make_mask(visited, demands, remaining_capacity, route_has_customer):
        """
        Mask visited or capacity-infeasible customers.
        The depot is selectable only after at least one customer has been
        visited on the current route (avoids consecutive depot selections).
        """
        customer_mask = visited[:, 1:] | (
            demands[:, 1:] > remaining_capacity.unsqueeze(1) + 1e-5
        )

        depot_mask = ~route_has_customer.unsqueeze(1)
        return torch.cat([depot_mask, customer_mask], dim=1)

    @staticmethod
    def _update_state(
        selected,
        visited,
        remaining_capacity,
        route_has_customer,
        demands,
    ):
        batch_size = selected.size(0)
        rows = torch.arange(batch_size, device=selected.device)
        is_customer = selected > 0
        safe_selected = selected.clamp(min=0)

        selected_demand = demands[rows, safe_selected]
        remaining_capacity = torch.where(
            is_customer,
            remaining_capacity - selected_demand,
            remaining_capacity,
        ).clamp(min=0.0, max=1.0)

        visited[rows[is_customer], selected[is_customer]] = True

        # Returning to the depot starts a fresh vehicle route.
        returned_to_depot = selected == 0
        remaining_capacity = torch.where(
            returned_to_depot,
            torch.ones_like(remaining_capacity),
            remaining_capacity,
        )
        route_has_customer = torch.where(
            returned_to_depot,
            torch.zeros_like(route_has_customer),
            route_has_customer | is_customer,
        )
        return visited, remaining_capacity, route_has_customer

    def forward(
        self,
        node_embeddings,
        norm_demands,
        target_sequence=None,
        max_steps=None,
        decode_type="greedy",
    ):
        """
        Args:
            node_embeddings: (B, N+1, embedding_dim), output of the encoder.
            norm_demands:    (B, N+1), depot demand is zero.
            target_sequence: Optional (B, T) expert sequence, beginning with 0.
                             Padding positions must be -1.
            max_steps:       Maximum generated actions during inference.
            decode_type:     "greedy" or "sampling" for inference.

        Returns:
            Training:
                logits: (B, T-1, N+1), masked pointer logits.
                predictions: (B, T-1), argmax predictions.
            Inference:
                logits: (B, generated_steps, N+1).
                predictions: (B, generated_steps).
                The generated sequence includes the first selected action after
                the initial depot and ends with a return to depot.
        """
        if node_embeddings.ndim != 3:
            raise ValueError("node_embeddings must have shape (B, N+1, D).")
        if norm_demands.ndim != 2:
            raise ValueError("norm_demands must have shape (B, N+1).")
        if node_embeddings.shape[:2] != norm_demands.shape:
            raise ValueError("Node embeddings and demands must have matching B and N+1.")
        if node_embeddings.size(-1) != self.embedding_dim:
            raise ValueError(
                f"Expected embedding_dim={self.embedding_dim}, "
                f"got {node_embeddings.size(-1)}."
            )

        batch_size, num_nodes, _ = node_embeddings.shape
        device = node_embeddings.device
        demands = norm_demands.to(device=device, dtype=node_embeddings.dtype)

        if torch.any(demands[:, 0].abs() > 1e-6):
            raise ValueError("The depot demand at index 0 must be zero.")
        if torch.any(demands[:, 1:] > 1.0 + 1e-6):
            raise ValueError("Normalized customer demands cannot exceed capacity 1.0.")

        projected_nodes = self.encoder_projection(node_embeddings)

        visited = torch.zeros(
            batch_size, num_nodes, dtype=torch.bool, device=device
        )
        visited[:, 0] = True  # The depot is not a customer to be served.
        remaining_capacity = torch.ones(batch_size, device=device, dtype=demands.dtype)
        route_has_customer = torch.zeros(batch_size, dtype=torch.bool, device=device)

        state = self._initial_state(node_embeddings)
        previous_node = torch.zeros(batch_size, dtype=torch.long, device=device)
        previous_embedding = node_embeddings[:, 0]

        if target_sequence is not None:
            if target_sequence.ndim != 2 or target_sequence.size(0) != batch_size:
                raise ValueError("target_sequence must have shape (B, T).")
            if target_sequence.size(1) < 2:
                raise ValueError("target_sequence must contain at least two nodes.")
            if torch.any(target_sequence[:, 0] != 0):
                raise ValueError("Every target sequence must begin with depot index 0.")

            target_sequence = target_sequence.to(device=device, dtype=torch.long)
            all_logits = []
            all_predictions = []

            for t in range(target_sequence.size(1) - 1):
                target = target_sequence[:, t + 1]
                active = target >= 0

                decoder_state, state = self._rnn_step(
                    previous_embedding, remaining_capacity, state
                )
                logits = self._pointer_logits(decoder_state, projected_nodes)

                mask = self._make_mask(
                    visited, demands, remaining_capacity, route_has_customer
                )
                logits = logits.masked_fill(mask, float("-inf"))
                logits = logits.masked_fill(~active.unsqueeze(1), 0.0)

                prediction = logits.argmax(dim=-1)
                all_logits.append(logits)
                all_predictions.append(prediction)

                # Use the expert's previous action to update the state
                # (teacher forcing), not the model's prediction.
                safe_target = target.clamp(min=0, max=num_nodes - 1)
                if torch.any(active & (target >= num_nodes)):
                    raise ValueError("A target node index is outside the node range.")

                selected_for_update = torch.where(
                    active, safe_target, previous_node
                )
                visited, remaining_capacity, route_has_customer = self._update_state(
                    selected_for_update,
                    visited,
                    remaining_capacity,
                    route_has_customer,
                    demands,
                )

                previous_node = torch.where(active, safe_target, previous_node)
                previous_embedding = node_embeddings[
                    torch.arange(batch_size, device=device), previous_node
                ]

            return torch.stack(all_logits, dim=1), torch.stack(all_predictions, dim=1)

        # Greedy or categorical sampling inference.
        if decode_type not in {"greedy", "sampling"}:
            raise ValueError("decode_type must be 'greedy' or 'sampling'.")

        if max_steps is None:
            # At most N customer visits, plus a conservative allowance for
            # depot returns between vehicle routes and the final depot return.
            max_steps = 2 * (num_nodes - 1) + 1

        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        all_logits = []
        all_predictions = []

        for _ in range(max_steps):
            decoder_state, state = self._rnn_step(
                previous_embedding, remaining_capacity, state
            )
            logits = self._pointer_logits(decoder_state, projected_nodes)

            mask = self._make_mask(
                visited, demands, remaining_capacity, route_has_customer
            )
            logits = logits.masked_fill(mask, float("-inf"))

            # Once all customers have been served, force a final depot action.
            all_customers_visited = visited[:, 1:].all(dim=1)
            force_depot = all_customers_visited & ~finished
            logits[force_depot] = float("-inf")
            logits[force_depot, 0] = 0.0

            # Finished rows are padded with -1 and do not affect other rows.
            logits[finished] = 0.0
            logits[finished, 0] = float("-inf")

            if decode_type == "greedy":
                selected = logits.argmax(dim=-1)
            else:
                probabilities = F.softmax(logits, dim=-1)
                selected = torch.multinomial(probabilities, num_samples=1).squeeze(-1)

            selected = torch.where(finished, -torch.ones_like(selected), selected)

            all_logits.append(logits)
            all_predictions.append(selected)

            active = ~finished
            safe_selected = selected.clamp(min=0)
            visited, remaining_capacity, route_has_customer = self._update_state(
                safe_selected,
                visited,
                remaining_capacity,
                route_has_customer,
                demands,
            )

            just_finished = active & all_customers_visited & (selected == 0)
            finished = finished | just_finished

            previous_node = torch.where(active, safe_selected, previous_node)
            previous_embedding = node_embeddings[
                torch.arange(batch_size, device=device), previous_node
            ]

            if finished.all():
                break

        return torch.stack(all_logits, dim=1), torch.stack(all_predictions, dim=1)


if __name__ == "__main__":
    torch.manual_seed(7)

    batch_size = 2
    num_customers = 10
    embedding_dim = 128

    embeddings = torch.randn(batch_size, num_customers + 1, embedding_dim)
    demands = torch.rand(batch_size, num_customers + 1) * 0.2
    demands[:, 0] = 0.0

    # Demonstrate both recurrent-cell choices.
    for cell_type in ("GRU", "LSTM"):
        decoder = ViARPointerDecoder(
            embedding_dim=embedding_dim,
            hidden_dim=128,
            rnn_type=cell_type,
        )

        logits, predictions = decoder(
            embeddings,
            demands,
            max_steps=2 * num_customers + 1,
        )
        print(
            f"{cell_type}: logits={tuple(logits.shape)}, "
            f"predictions={tuple(predictions.shape)}"
        )
