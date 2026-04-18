import torch
import torch.nn as nn

from models.bert import BertModel


class BertForPretraining(nn.Module):
    def __init__(self, vocab_size, d_model, num_heads, num_layers, d_ff, dropout, seq_len):
        super().__init__()

        self.bert = BertModel(vocab_size, d_model, num_heads, num_layers, d_ff, dropout, seq_len)

        self.nsp_head = nn.Linear(d_model, 2)

        self.mlm_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, vocab_size)
        )

        self.loss_fct = nn.CrossEntropyLoss()

    def forward(self, input_ids, segment_ids, mlm_labels, nsp_label):
        encoder_output = self.bert(input_ids, segment_ids)

        cls_token_output = encoder_output[:, 0, :]
        nsp_logits = self.nsp_head(cls_token_output)

        mlm_logits = self.mlm_head(encoder_output)

        mlm_loss = self.loss_fct(
            mlm_logits.view(-1, mlm_logits.size(-1)),
            mlm_labels.view(-1)
        )

        nsp_loss = self.loss_fct(
            nsp_logits.view(-1, 2),
            nsp_label.view(-1)
        )

        total_loss = mlm_loss + nsp_loss

        return total_loss, nsp_logits, mlm_logits