from django import forms

class UploadDatasetForm(forms.Form):
    dataset = forms.FileField(label='Загрузите CSV или Excel файл')
    instructions = forms.CharField(
        widget=forms.Textarea,
        label='Контекст или инструкции (что именно искать?)',
        required=False
    )