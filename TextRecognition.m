%% TEXT RECOGNITION WITH IMAGE PROCESSING AND ANNOTATION EVALUATION
%
% Required:
%   - Image Processing Toolbox
%   - Computer Vision Toolbox
%
% This script:
%   1. Loads one ChartQA training image and its matching annotation.
%   2. Compares full-image OCR before and after preprocessing.
%   3. Extracts annotated title and major axis-label regions.
%   4. Evaluates OCR within these known regions.
%
% Important:
%   - This does not train a model.
%   - Region evaluation measures recognition, not text detection.
%   - Only supported annotated text is evaluated.
%   - All local functions are at the bottom of this file.

clear;
clc;
close all;

%% 1. Check required toolbox functions
if isempty(which('ocr'))
    error(['Computer Vision Toolbox is required. ' ...
        'Open Home > Add-Ons and install Computer Vision Toolbox ' ...
        'using your MATLAB licence.']);
end

requiredImageFunctions = {'adapthisteq', 'medfilt2', 'imbinarize'};

for k = 1:numel(requiredImageFunctions)
    if isempty(which(requiredImageFunctions{k}))
        error(['Image Processing Toolbox is required. ' ...
            'Install it using MATLAB Add-Ons.']);
    end
end

%% 2. Settings
trainFolder = ...
    "C:\Users\USER\Documents\MATLAB\research project\ChartQA_Dataset\ChartQA Dataset\train";

trainImageFolder = fullfile(trainFolder, "png");
annotationFolder = fullfile(trainFolder, "annotations");

% Change this number to inspect another image.
imageIndex = 1;

% Bounding-box display threshold for full-image OCR.
% This does not filter the text used for evaluation.
displayThreshold = 0.40;

% Assumed annotation coordinate origin:
%   0 = zero-based coordinates
%   1 = one-based coordinates
% Verify the annotation alignment figure before trusting the metrics.
annotationOrigin = 0;

% Extra pixels around annotated text crops.
cropPadding = 3;

method = ["Original"; "Enhanced"; "Binary"];

%% 3. Load training images
if ~isfolder(trainImageFolder)
    error('Training image folder not found: %s', trainImageFolder);
end

if ~isfolder(annotationFolder)
    error('Annotation folder not found: %s', annotationFolder);
end

imdsTrain = imageDatastore(trainImageFolder, ...
    'IncludeSubfolders', true, ...
    'FileExtensions', ...
    {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'});

numberOfImages = numel(imdsTrain.Files);

if numberOfImages == 0
    error('No images found in: %s', trainImageFolder);
end

if ~isscalar(imageIndex) || ~isfinite(imageIndex) || ...
        imageIndex < 1 || imageIndex > numberOfImages || ...
        imageIndex ~= floor(imageIndex)

    error('imageIndex must be an integer between 1 and %d.', ...
        numberOfImages);
end

fprintf('Loaded %d training images.\n', numberOfImages);

%% 4. Read the selected image and matching JSON
imagePath = imdsTrain.Files{imageIndex};

fprintf('Processing image %d of %d:\n%s\n', ...
    imageIndex, numberOfImages, imagePath);

[originalImage, colourMap] = imread(imagePath);

if ~isempty(colourMap)
    originalImage = ind2rgb(originalImage, colourMap);
end

originalImage = im2uint8(originalImage);

[~, imageName, ~] = fileparts(imagePath);

annotationPath = fullfile( ...
    annotationFolder, [imageName '.json']);

if ~isfile(annotationPath)
    error('Matching annotation not found: %s', annotationPath);
end

annotation = jsondecode(fileread(annotationPath));

%% 5. Prepare full-image processing variants
if size(originalImage, 3) == 3
    grayImage = rgb2gray(originalImage);
else
    grayImage = originalImage;
end

% Enlarge smaller images by up to 2x.
% Large images are not enlarged.
largestDimension = max(size(grayImage));
scaleFactor = min(2, max(1, 2000 / largestDimension));

[enhancedImage, binaryImage, resizedImage, denoisedImage] = ...
    prepareTextImage(grayImage, scaleFactor);

%% 6. Run OCR on the three full-image variants
fullImageVariants = {originalImage, enhancedImage, binaryImage};

numberOfMethods = numel(method);
fullResults = cell(numberOfMethods, 1);
ocrTimeSeconds = zeros(numberOfMethods, 1);
recognisedWords = zeros(numberOfMethods, 1);
meanConfidence = zeros(numberOfMethods, 1);

for methodIndex = 1:numberOfMethods
    fprintf('\nRunning full-image OCR: %s...\n', ...
        char(method(methodIndex)));

    tic;
    fullResults{methodIndex} = ...
        ocr(fullImageVariants{methodIndex});
    ocrTimeSeconds(methodIndex) = toc;

    recognisedWords(methodIndex) = ...
        numel(fullResults{methodIndex}.Words);

    meanConfidence(methodIndex) = ...
        averageConfidence(fullResults{methodIndex});
end

%% 7. Display each image-processing stage in a separate large window
stageImages = {originalImage, grayImage, resizedImage, ...
    denoisedImage, enhancedImage, binaryImage};
stageNames = {'Original Image', 'Grayscale', 'Resized', ...
    'Median Filtering', 'Contrast Enhancement', 'Adaptive Thresholding'};

for stageIndex = 1:numel(stageImages)
    showLargeImage(stageImages{stageIndex}, stageNames{stageIndex});
end

%% 8. Display OCR word boxes on the enhanced image
enhancedResult = fullResults{2};

wordScores = enhancedResult.WordConfidences(:);
wordLabels = enhancedResult.Words(:);
wordBoxes = enhancedResult.WordBoundingBoxes;

validWords = isfinite(wordScores) & ...
    wordScores >= displayThreshold & ...
    ~cellfun(@isempty, wordLabels);

showLargeImage(enhancedImage, 'Full-Image OCR Word Boxes');
hold on;

for wordIndex = find(validWords).'
    box = wordBoxes(wordIndex, :);

    rectangle('Position', box, ...
        'EdgeColor', 'g', ...
        'LineWidth', 1.5);

    text(box(1), max(1, box(2) - 3), wordLabels{wordIndex}, ...
        'Color', 'r', ...
        'BackgroundColor', 'w', ...
        'FontSize', 9, ...
        'Interpreter', 'none', ...
        'VerticalAlignment', 'bottom');
end

hold off;
title('Recognised Words on Enhanced Image', 'Color', 'k', 'FontSize', 18);

%% 9. Print full-image OCR text
for methodIndex = 1:numberOfMethods
    fprintf('\n========== %s IMAGE ==========\n', ...
        upper(char(method(methodIndex))));

    fprintf('%s\n', fullResults{methodIndex}.Text);
end

%% 10. Summarise full-image OCR
% These times exclude preprocessing.
summaryTable = table( ...
    method, recognisedWords, meanConfidence, ocrTimeSeconds, ...
    'VariableNames', ...
    {'Method', 'WordCount', 'MeanConfidence', 'OCRTimeSeconds'});

fprintf('\n========== FULL-IMAGE OCR SUMMARY ==========\n');
disp(summaryTable);

fprintf(['OCR confidence and word count are not measures ' ...
    'of recognition accuracy.\n']);

%% 11. Extract annotated text regions
% Supported regions:
%   - Chart title
%   - Major x-axis labels
%   - Major y-axis labels
%
% Model/bar bounding boxes are deliberately excluded because
% they describe graphical marks rather than text locations.

[regionBoxes, referenceTexts, regionTypes] = ...
    extractChartTextRegions(annotation);

numberOfRegions = numel(referenceTexts);

if numberOfRegions == 0
    error(['No supported text annotations found. ' ...
        'Inspect the JSON structure for this image.']);
end

fprintf('\nFound %d supported annotated text regions.\n', ...
    numberOfRegions);

%% 12. Evaluate OCR within annotated regions
predictions = strings(numberOfRegions, numberOfMethods);
editCounts = zeros(numberOfRegions, numberOfMethods);
referenceLengths = zeros(numberOfRegions, 1);
exactMatches = false(numberOfRegions, numberOfMethods);

imageHeight = size(originalImage, 1);
imageWidth = size(originalImage, 2);

showLargeImage(originalImage, 'Annotation Alignment Check');
hold on;

for regionIndex = 1:numberOfRegions
    box = regionBoxes(regionIndex, :);

    if any(~isfinite(box)) || box(3) <= 0 || box(4) <= 0
        error('Invalid annotation box for region %d.', regionIndex);
    end

    % Convert annotation coordinates to MATLAB pixel indices.
    x1 = max(1, ...
        floor(box(1) - annotationOrigin) + 1 - cropPadding);

    y1 = max(1, ...
        floor(box(2) - annotationOrigin) + 1 - cropPadding);

    x2 = min(imageWidth, ...
        ceil(box(1) - annotationOrigin + box(3)) + cropPadding);

    y2 = min(imageHeight, ...
        ceil(box(2) - annotationOrigin + box(4)) + cropPadding);

    if x2 < x1 || y2 < y1
        error('Annotation region %d lies outside the image.', ...
            regionIndex);
    end

    % Draw the actual crop boundaries.
    rectangle('Position', ...
        [x1 - 0.5, y1 - 0.5, x2 - x1 + 1, y2 - y1 + 1], ...
        'EdgeColor', 'g', ...
        'LineWidth', 1.5);

    text(x1, y1, sprintf('%d', regionIndex), ...
        'Color', 'r', ...
        'BackgroundColor', 'w', ...
        'FontSize', 9, ...
        'Interpreter', 'none');

    originalCrop = originalImage(y1:y2, x1:x2, :);

    % Apply the same processing recipe to each annotated crop.
    [enhancedCrop, binaryCrop] = ...
        prepareTextImage(originalCrop, scaleFactor);

    cropVariants = {originalCrop, enhancedCrop, binaryCrop};

    reference = normaliseText(referenceTexts(regionIndex));
    referenceLengths(regionIndex) = strlength(reference);

    fprintf('Evaluating region %d/%d: %s\n', ...
        regionIndex, numberOfRegions, char(referenceTexts(regionIndex)));

    for methodIndex = 1:numberOfMethods
        cropResult = ocr(cropVariants{methodIndex});

        prediction = normaliseText(cropResult.Text);
        predictions(regionIndex, methodIndex) = prediction;

        editCounts(regionIndex, methodIndex) = ...
            editDistance(char(reference), char(prediction));

        exactMatches(regionIndex, methodIndex) = ...
            strcmp(reference, prediction);
    end
end

hold off;
title('Verify That Each Numbered Box Surrounds Its Expected Text', ...
    'Color', 'k', 'FontSize', 16);
drawnow;

%% 13. Display predictions for every annotated region
regionResults = table( ...
    (1:numberOfRegions)', ...
    regionTypes, ...
    referenceTexts, ...
    predictions(:, 1), ...
    predictions(:, 2), ...
    predictions(:, 3), ...
    'VariableNames', ...
    {'Region', 'Type', 'GroundTruth', ...
     'OriginalOCR', 'EnhancedOCR', 'BinaryOCR'});

fprintf('\n========== REGION PREDICTIONS ==========\n');
disp(regionResults);

%% 14. Calculate recognition metrics
% Aggregate character error rate:
%   total character edits / total reference characters
%
% Exact region accuracy:
%   percentage of complete annotated strings recognised correctly
%
% A region may contain several words, so exact region accuracy
% is not the same as word accuracy.

totalReferenceCharacters = sum(referenceLengths);

if totalReferenceCharacters == 0
    error('The extracted reference text contains no characters.');
end

characterErrorRate = ...
    sum(editCounts, 1)' / totalReferenceCharacters;

exactRegionAccuracyPercent = ...
    100 * mean(exactMatches, 1)';

evaluationTable = table( ...
    method, ...
    characterErrorRate, ...
    exactRegionAccuracyPercent, ...
    'VariableNames', ...
    {'Method', 'CharacterErrorRate', 'ExactRegionAccuracyPercent'});

fprintf('\n========== ANNOTATED REGION EVALUATION ==========\n');
disp(evaluationTable);

%% 15. Plot recognition results
createLargeFigure('Character Error Rate');
bar(100 * characterErrorRate);
xticks(1:numberOfMethods);
xticklabels(method);
ylabel('Character Error Rate (%)');
title('Lower Is Better');
grid on;

createLargeFigure('Exact Region Accuracy');
bar(exactRegionAccuracyPercent);
xticks(1:numberOfMethods);
xticklabels(method);
ylabel('Exact Region Accuracy (%)');
ylim([0 100]);
title('Higher Is Better');
grid on;

%% 16. Explain evaluation scope
fprintf('\n========== EVALUATION NOTES ==========\n');

fprintf(['1. Check the annotation alignment figure before ' ...
    'trusting the metrics.\n']);

fprintf(['2. Evaluation covers only the title and major axis ' ...
    'labels extracted from the JSON.\n']);

fprintf(['3. OCR is run separately on known text crops. ' ...
    'These scores do not measure full-image text detection.\n']);

fprintf(['4. The crop experiment applies preprocessing after ' ...
    'cropping, so its output may differ from full-image OCR.\n']);

fprintf(['5. Evaluation ignores case and collapses repeated ' ...
    'whitespace, while preserving punctuation.\n']);

fprintf(['6. Character error rate can exceed 100%% when ' ...
    'there are many inserted characters.\n']);

fprintf(['7. This is a single training-image development check, ' ...
    'not final test-set accuracy.\n']);

fprintf('\nProcessing complete.\n');

%% LOCAL FUNCTIONS
% Keep these functions below all main script code.

function [enhanced, binary, resized, denoised] = ...
        prepareTextImage(inputImage, scaleFactor)

    if size(inputImage, 3) == 3
        gray = rgb2gray(inputImage);
    else
        gray = inputImage;
    end

    gray = im2uint8(gray);

    resized = imresize(gray, scaleFactor);

    % Symmetric padding reduces artificial dark borders.
    denoised = medfilt2(resized, [3 3], 'symmetric');

    enhanced = adapthisteq(denoised, ...
        'ClipLimit', 0.01);

    % Assumes dark text on a lighter background.
    binary = imbinarize(enhanced, ...
        'adaptive', ...
        'ForegroundPolarity', 'dark', ...
        'Sensitivity', 0.45);
end

function value = averageConfidence(result)
    scores = result.WordConfidences;
    scores = scores(isfinite(scores));

    if isempty(scores)
        value = NaN;
    else
        value = mean(scores);
    end
end

function textOut = normaliseText(textIn)
    textOut = lower(strtrim(string(textIn)));
    textOut = regexprep(textOut, '\s+', ' ');
end

function distance = editDistance(reference, prediction)
    % Levenshtein distance:
    % minimum insertions, deletions and substitutions.
    n = length(reference);
    m = length(prediction);

    previousRow = 0:m;

    for i = 1:n
        currentRow = zeros(1, m + 1);
        currentRow(1) = i;

        for j = 1:m
            substitutionCost = ...
                double(reference(i) ~= prediction(j));

            currentRow(j + 1) = min([
                previousRow(j + 1) + 1
                currentRow(j) + 1
                previousRow(j) + substitutionCost
            ]);
        end

        previousRow = currentRow;
    end

    distance = previousRow(end);
end

function [boxes, texts, types] = extractChartTextRegions(annotation)
    boxes = zeros(0, 4);
    texts = strings(0, 1);
    types = strings(0, 1);

    if ~isfield(annotation, 'general_figure_info')
        return;
    end

    info = annotation.general_figure_info;

    if ~isstruct(info) || ~isscalar(info)
        return;
    end

    % Extract the title.
    if isfield(info, 'title') && isstruct(info.title) && ...
            isscalar(info.title) && ...
            isfield(info.title, 'text') && ...
            isfield(info.title, 'bbox')

        titleText = string(info.title.text);

        if isscalar(titleText) && ~ismissing(titleText) && ...
                strlength(strtrim(titleText)) > 0

            b = info.title.bbox;

            boxes(end+1, :) = boxToRow(b);
            texts(end+1, 1) = titleText;
            types(end+1, 1) = "title";
        end
    end

    % Extract major axis labels.
    axisNames = {'x_axis', 'y_axis'};

    for axisIndex = 1:numel(axisNames)
        axisName = axisNames{axisIndex};

        if ~isfield(info, axisName)
            continue;
        end

        axisInfo = info.(axisName);

        if ~isstruct(axisInfo) || ~isscalar(axisInfo) || ...
                ~isfield(axisInfo, 'major_labels')
            continue;
        end

        labels = axisInfo.major_labels;

        if ~isstruct(labels) || ~isscalar(labels) || ...
                ~isfield(labels, 'values') || ...
                ~isfield(labels, 'bboxes')
            continue;
        end

        values = string(labels.values);
        values = values(:);
        boundingBoxes = labels.bboxes;

        if numel(values) ~= numel(boundingBoxes)
            error('Label/box count mismatch in %s.', axisName);
        end

        for labelIndex = 1:numel(values)
            if ismissing(values(labelIndex)) || ...
                    strlength(strtrim(values(labelIndex))) == 0
                continue;
            end

            if iscell(boundingBoxes)
                b = boundingBoxes{labelIndex};
            else
                b = boundingBoxes(labelIndex);
            end

            boxes(end+1, :) = boxToRow(b);
            texts(end+1, 1) = values(labelIndex);
            types(end+1, 1) = string(axisName);
        end
    end
end

function row = boxToRow(box)
    requiredFields = {'x', 'y', 'w', 'h'};

    if ~isstruct(box) || ~isscalar(box) || ...
            ~all(isfield(box, requiredFields))
        error('Unsupported bounding-box format in annotation.');
    end

    row = zeros(1, 4);

    for k = 1:4
        value = box.(requiredFields{k});

        if ~isnumeric(value) || ~isscalar(value) || ~isfinite(value)
            error('Invalid bounding-box coordinate in annotation.');
        end

        row(k) = double(value);
    end
end
function fig = createLargeFigure(figureName)
    % A separate normal window, independent of docked-figure preferences.
    fig = figure('Name', figureName, 'NumberTitle', 'off', ...
        'Color', 'w', 'WindowStyle', 'normal', ...
        'Units', 'normalized', 'Position', [0.03 0.06 0.94 0.86]);
    if isprop(fig, 'WindowState')
        fig.WindowState = 'maximized';
    end
    ax = axes('Parent', fig, 'Color', 'w', ...
        'XColor', 'k', 'YColor', 'k', 'FontSize', 14);
    ax.Title.Color = 'k';
    ax.Title.FontSize = 18;
    ax.XLabel.Color = 'k';
    ax.YLabel.Color = 'k';
end

function showLargeImage(imageData, stageName)
    fig = createLargeFigure(stageName);
    ax = get(fig, 'CurrentAxes');
    imshow(imageData, 'Parent', ax, 'InitialMagnification', 'fit');
    title(ax, stageName, 'Color', 'k', 'FontSize', 18, ...
        'FontWeight', 'bold', 'Interpreter', 'none');
    % Use the figure toolbar to zoom or pan for small chart text.
    drawnow;
end
