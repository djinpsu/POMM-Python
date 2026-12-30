A partially observable Markov model (POMM) can capture context-dependent transitions between symbols in sequences. 
For example, the syllable sequences of Bengalese finches can be described using POMMs 
(Jin & Kozhevnikov, PLoS Comput Biol, 2011; Lu et al., J Neurosci, 2025).
Here is the code used in Lu et al. (J Neurosci, 2025), updated on 3/27/2026 - 12/30/2026. 

A POMM is a Markov transition model defined in a state space. To capture context dependence, 
some symbols must be represented by multiple states. 
This many-to-one mapping from states to symbols is characteristic of POMMs. 
The goal of the code is to determine the minimum number of states required for each symbol.

Major update: 3/27/2026. A more robust method of inferring POMM is introduced. The new method is
    NGramPOMMSearch
    
Major update: 4/21/2026. An important bug fixed. Download all files and compile fresh if used the previous version. 

Major update: 5/1/2026. Optimized C code for reduction of memory usage. Various bug fixes. The number of processes used 
    is automatically set in POMM.py. If needed to reduce CPU usage, change nProc in POMM.py. 

Major update: 6/4/2026, 6/10/2026, 6/22/2026. Fixed bugs in BWPOMMC in libPOMMC.c, and in POMM.py increased BWRerun to 200 for more optimal transition matrix P, 
    and fixed bugs in MinPOMMSimpDeleteStates. Reduced pValue to 0.01 to promote stability of the POMM from run to run. Increased pValue by 0.01 for testing models during the states merging. When deleting states, pValue is used. This enhances robustness of the inference process. 

Minor update: 7/9/2026. Removed sparcity control in BWPOMMC.     

Major update: 7/16/2026. Fixed a bug in generating the random number seeds in Pb sampling. The inferenence is much more reliable now!

Major update: 7/22/2026. NGramPOMMSearch. Now the inference is entirely based on state merging. No Baum-Welch algorithm is used. 

Major update: 7/23/2026. Corrected multiple processing calling issue to speed up the code. 

Major update: 12/26/2026. NGramPOMMSearch now refits the transition probabilities with the Baum-Welch algorithm after every merge, 
    before the merged model is tested. Each refit is one run that starts from the merged model, not a set of random restarts. 
    This is the default. Set refitAfterMerge=False to infer by state merging alone, as in the 7/22/2026 version. 
    Groups of states to merge are now proposed in several ways (stateMergeMethod="multiview"). 
    The C code is also much faster. Download all files and run make again. POMM.py does not work with a library compiled from the older version. 

Major update: 12/29/2026. Much faster inference for models with many states (hundreds or more). Small models take about as long as before. 
    Refitting merged pairs and merged groups of states, the distances between states, and the expected numbers of visits to the states 
    are now computed from the existing transitions only, not from full matrices. Counting the unique sequences is also faster. 
    The method is the same. With the same seed the number of states can occasionally differ slightly from the previous version, 
    because near-ties between groups of states can be broken differently. 
    Download all files and run make again. POMM.py needs the updated C library. 

Major update: 12/30/2026. The Pbeta test now uses exact sequence probabilities. The sequences sampled from a model are scored by their exact probabilities, 
    in the same way as the observed sequences. The earlier sampling cut off rare sequences, so it rejected correct models too often, 
    and the inferred models could keep more states than needed. 
    Merging of states now starts from the shortest n-gram model with p-value of at least 0.5, not from the first one accepted. 
    The number of states can differ from the previous versions, and is often smaller. 
    With the same seeds, the test gives the same p-value for a model on every machine. 
    To get the earlier behavior, set nullSampler='enumeration' and ngramPValue=0. 
    An unfinished run saved by an earlier version cannot be continued with the new test. Delete its intermediate file (its name ends in .inter.dat) to start over. 
    Download all files, including the new file pomm_exact_core.h, and run make again. 
   
        Default POMM inferenece method
   
        Construct POMM using n-gram model.
        Successively build n-gram transition models, and test for Pbeta significance.
        Then merge states. After each merge the transition probabilities are refitted, and the merged model is tested for Pbeta significance. 
   
        S, P, pv, PBs, PbT = NGramPOMMSearch(osIn, pValue=0.01, Pcut=0.001, nSample=10000, ngramStart=1, fnSave=None, refitAfterMerge=True)

        Inputs: 
        
        osIn    - list of observed sequences. Symbols must be 1,2,...,n, where n is the number of symbols. 
        pValue  - p-value for accepting the POMM using Pc. 
        nSample - number of samples for calculating pValue. 
        ngramStart - starting ngram, 1, MARKOV, 2, second oreder Markov, etc.
        Pcut - ignore transition probabilities below this value
        fnSave - file name for saving intermediate results. An interrupted run resumes from them. 
        refitAfterMerge - refit the transition probabilities after every merge. Default is True. 
        ngramPValue - merging starts from the shortest n-gram model with p-value at or above this. Default is 0.5. 
        nullSampler - 'exact' (default), or 'enumeration' for the sampling used before 12/30/2026. 
        stateMergeMethod - how groups of states to merge are proposed, 'multiview' (default), 'dendrogram', or 'threshold'. 
        stateMergeParam - [maxV, minV, step], used only when stateMergeMethod='threshold'. 
                                        Values tested from maxV to minV decreasing with step. Stops at the first pv > pValue. 

        Return: 
        
        S - the final state
        P - the final transition prob
        pv - p-value of the observed seqeunce
        PBs - PBs sampled from the final model
        PbT - Pb of the observed sequences on the final model


To run the code, first install the Python packages:

     python -m pip install numpy scipy matplotlib scikit-learn

Then compile the C library:

     make

To check the installation (optional), do

     python -m unittest test_pomm_refit test_pomm_exact

The state transition diagrams are plotted with GraphViz. Make sure to install it from

     https://graphviz.org

Then run 

     python coolingBengaleseFinch.py

This code can be modified for your own data. 

Toy models were used to illustrate the method in Lu et al. (J Neurosci, 2025). To run the toy model, do

     python ToyModels.py 

Note that the POMM inference method has been updated since the paper, most recently on 12/30/2026. The results are bit different from those in the paper. 

Useful concepts:

    State vector: S = [0, -1, 'A', 'B', 'C', 'C', 'D', 'E']
    This specificies the symbol associated with each state. 
    0:  start state
    -1: end state
    In this example 'A', 'B', 'D', 'E' are associated with one state each. 
    'C' is associated with two states. 

    Transition probabilities P: transition probabilties between the states.   

Another example is coolingBengaleseFinch.py. This file takes sequences in the file 150mA_u_left_tl.annot_observed_sequences.txt and learns POMM. 
The user can dapat this code to use their own sequences. 

The inference algorithm was developed by Dezhe Jin, and should be referred to as the Jin algorithm for inferring POMM. Please cite the paper:

    Jiali Lu, Sumithra Surendralal, Kristofer E Bouchard, and Dezhe Z. Jin, 
    "Partially observable Markov models inferred using statistical tests reveal context-dependent syllable transitions in Bengalese finch songs", 
    Journal of Neuroscience, 8, e0522242024 (2025)   
        
    @article{lu2025partially,
      title={Partially observable Markov models inferred using statistical tests reveal context-dependent syllable transitions in Bengalese finch songs},
      author={Lu, Jiali and Surendralal, Sumithra and Bouchard, Kristofer E and Jin, Dezhe Z},
      journal={Journal of Neuroscience},
      year={2025},
      publisher={Society for Neuroscience}
    }         

  
