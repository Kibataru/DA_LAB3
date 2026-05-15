from django.shortcuts import render
from django.core.files.storage import FileSystemStorage
from .forms import UploadDatasetForm
from .agent import analyze_dataset
import os

def index(request):
    result = None
    if request.method == 'POST':
        form = UploadDatasetForm(request.POST, request.FILES)
        if form.is_valid():
            uploaded_file = request.FILES['dataset']
            instructions = form.cleaned_data['instructions']

            fs = FileSystemStorage()
            filename = fs.save(uploaded_file.name, uploaded_file)
            file_path = fs.path(filename)

            result = analyze_dataset(file_path, instructions)

            os.remove(file_path)
    else:
        form = UploadDatasetForm()

    return render(request, 'main/index.html', {'form': form, 'result': result})